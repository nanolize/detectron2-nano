# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.layers import ShapeSpec, cat
from detectron2.utils.events import get_event_storage
from detectron2.utils.registry import Registry

# Point heads predict from per-point features; they are built as `obj(cfg, input_shape)`.
POINT_HEAD_REGISTRY = Registry("POINT_HEAD")


def roi_mask_point_loss(mask_logits, instances, point_labels):
    """
    Args:
        mask_logits (Tensor): (R, C, P), or (R, 1, P) if class-agnostic.
        instances (list[Instances]): per image, R in total, with gt_classes.
        point_labels (Tensor): (R, P); points labeled -1 are ignored.

    Returns:
        Tensor: the scalar binary cross entropy; also logs "point/accuracy".
    """
    cls_agnostic_mask = mask_logits.size(1) == 1
    if point_labels.shape[0] == 0:
        return mask_logits.sum() * 0
    assert point_labels.numel() > 0, point_labels.shape

    if cls_agnostic_mask:
        mask_logits = mask_logits[:, 0]
    else:
        gt_classes = cat(
            [x.gt_classes.to(dtype=torch.int64) for x in instances if len(x) > 0], dim=0
        )
        mask_logits = mask_logits[torch.arange(mask_logits.size(0)), gt_classes]

    point_ignores = point_labels == -1
    mask_accurate = (mask_logits > 0.0) == point_labels.to(dtype=torch.uint8)
    mask_accurate = mask_accurate[~point_ignores]
    mask_accuracy = mask_accurate.nonzero().size(0) / max(mask_accurate.numel(), 1.0)
    get_event_storage().put_scalar("point/accuracy", mask_accuracy)

    return F.binary_cross_entropy_with_logits(
        mask_logits, point_labels.to(dtype=torch.float32), weight=~point_ignores, reduction="mean"
    )


@POINT_HEAD_REGISTRY.register()
class StandardPointHead(nn.Module):
    """An MLP over points (1x1 conv1d layers) on fine-grained and coarse prediction features."""

    def __init__(self, cfg, input_shape: ShapeSpec):
        super().__init__()
        head = cfg.MODEL.POINT_HEAD
        num_classes = head.NUM_CLASSES
        self.coarse_pred_each_layer = head.COARSE_PRED_EACH_LAYER

        fc_dim_in = input_shape.channels + num_classes
        self.fc_layers = []
        for k in range(head.NUM_FC):
            fc = nn.Conv1d(fc_dim_in, head.FC_DIM, kernel_size=1, stride=1, padding=0, bias=True)
            self.add_module("fc{}".format(k + 1), fc)
            self.fc_layers.append(fc)
            fc_dim_in = head.FC_DIM + (num_classes if self.coarse_pred_each_layer else 0)

        self.predictor = nn.Conv1d(
            fc_dim_in, 1 if head.CLS_AGNOSTIC_MASK else num_classes, kernel_size=1
        )

        for layer in self.fc_layers:
            weight_init.c2_msra_fill(layer)
        nn.init.normal_(self.predictor.weight, std=0.001)
        nn.init.constant_(self.predictor.bias, 0)

    def forward(self, fine_grained_features, coarse_features):
        x = torch.cat((fine_grained_features, coarse_features), dim=1)
        for layer in self.fc_layers:
            x = F.relu(layer(x))
            if self.coarse_pred_each_layer:
                x = cat((x, coarse_features), dim=1)
        return self.predictor(x)


@POINT_HEAD_REGISTRY.register()
class ImplicitPointHead(nn.Module):
    """An MLP over points whose weights are given per instance, as `num_params` values."""

    def __init__(self, cfg, input_shape: ShapeSpec):
        super().__init__()
        head = cfg.MODEL.POINT_HEAD
        self.num_layers = head.NUM_FC + 1  # with the prediction layer
        self.channels = head.FC_DIM
        self.image_feature_enabled = cfg.MODEL.IMPLICIT_POINTREND.IMAGE_FEATURE_ENABLED
        self.positional_encoding_enabled = cfg.MODEL.IMPLICIT_POINTREND.POS_ENC_ENABLED
        self.num_classes = 1 if head.CLS_AGNOSTIC_MASK else head.NUM_CLASSES
        self.in_channels = input_shape.channels if self.image_feature_enabled else 0
        if self.positional_encoding_enabled:
            self.in_channels += 256
            self.register_buffer("positional_encoding_gaussian_matrix", torch.randn((2, 128)))
        assert self.in_channels > 0
        assert self.num_layers >= 2

        dims = [self.in_channels] + [self.channels] * (self.num_layers - 1) + [self.num_classes]
        self.num_weight_params = [i * o for i, o in zip(dims, dims[1:])]
        self.num_bias_params = dims[1:]
        self.num_params = sum(self.num_weight_params) + sum(self.num_bias_params)

    def forward(self, fine_grained_features, point_coords, parameters):
        """
        Args:
            fine_grained_features: (R, C, P); point_coords: (R, P, 2); parameters: (R, num_params).
        """
        num_instances = fine_grained_features.size(0)
        num_points = fine_grained_features.size(2)

        if num_instances == 0:
            return torch.zeros((0, 1, num_points), device=fine_grained_features.device)

        if self.positional_encoding_enabled:
            locations = 2 * point_coords.reshape(num_instances * num_points, 2) - 1
            locations = locations @ self.positional_encoding_gaussian_matrix.to(locations.device)
            locations = 2 * np.pi * locations
            locations = torch.cat([torch.sin(locations), torch.cos(locations)], dim=1)
            locations = locations.reshape(num_instances, num_points, 256).permute(0, 2, 1)
            if self.image_feature_enabled:
                fine_grained_features = torch.cat([locations, fine_grained_features], dim=1)
            else:
                fine_grained_features = locations

        mask_feat = fine_grained_features.reshape(num_instances, self.in_channels, num_points)
        weights, biases = self._parse_params(
            parameters,
            self.in_channels,
            self.channels,
            self.num_classes,
            self.num_weight_params,
            self.num_bias_params,
        )
        point_logits = self._dynamic_mlp(mask_feat, weights, biases, num_instances)
        return point_logits.reshape(-1, self.num_classes, num_points)

    @staticmethod
    def _dynamic_mlp(features, weights, biases, num_instances):
        assert features.dim() == 3, features.dim()
        x = features
        for i, (w, b) in enumerate(zip(weights, biases)):
            x = torch.einsum("nck,ndc->ndk", x, w) + b
            if i < len(weights) - 1:
                x = F.relu(x)
        return x

    @staticmethod
    def _parse_params(
        pred_params, in_channels, channels, num_classes, num_weight_params, num_bias_params
    ):
        """Splits (R, num_params) into per-layer weights (R, out, in) and biases (R, out, 1)."""
        assert pred_params.dim() == 2
        assert len(num_weight_params) == len(num_bias_params)
        assert pred_params.size(1) == sum(num_weight_params) + sum(num_bias_params)

        num_instances = pred_params.size(0)
        num_layers = len(num_weight_params)
        splits = torch.split_with_sizes(pred_params, num_weight_params + num_bias_params, dim=1)
        dims = [in_channels] + [channels] * (num_layers - 1) + [num_classes]
        weights = [
            w.reshape(num_instances, o, i) for w, i, o in zip(splits[:num_layers], dims, dims[1:])
        ]
        biases = [b.reshape(num_instances, o, 1) for b, o in zip(splits[num_layers:], dims[1:])]
        return weights, biases


def build_point_head(cfg, input_channels):
    return POINT_HEAD_REGISTRY.get(cfg.MODEL.POINT_HEAD.NAME)(cfg, input_channels)
