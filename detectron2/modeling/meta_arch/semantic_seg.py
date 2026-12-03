import numpy as np
from typing import Callable, Dict, Optional, Tuple, Union
import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config.config import configurable
from detectron2.layers.batch_norm import get_norm
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.layers.wrappers import Conv2d
from detectron2.structures.image_list import ImageList
from detectron2.utils.registry import Registry

from ..backbone.backbone import Backbone
from ..backbone.build import build_backbone
from ..postprocessing import sem_seg_postprocess
from .build import META_ARCH_REGISTRY

__all__ = [
    "SemanticSegmentor",
    "SEM_SEG_HEADS_REGISTRY",
    "SemSegFPNHead",
    "build_sem_seg_head",
]

# Entries are called as obj(cfg, input_shape).
SEM_SEG_HEADS_REGISTRY = Registry("SEM_SEG_HEADS")


def _pad_sem_seg(model, batched_inputs):
    """The "sem_seg" targets of the inputs as one (N, H, W) tensor, padded like the images."""
    targets = [x["sem_seg"].to(model.device) for x in batched_inputs]
    return ImageList.from_tensors(
        targets,
        model.backbone.size_divisibility,
        model.sem_seg_head.ignore_value,
        model.backbone.padding_constraints,
    ).tensor


@META_ARCH_REGISTRY.register()
class SemanticSegmentor(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        sem_seg_head: nn.Module,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
    ):
        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        return {
            "backbone": backbone,
            "sem_seg_head": build_sem_seg_head(cfg, backbone.output_shape()),
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs):
        """
        batched_inputs: per image a dict with "image" (C, H, W) and optionally "sem_seg"
            (the (H, W) ground truth) and the "height" and "width" wanted for the output.
        Returns the loss dict in training, else per image {"sem_seg": (K, height, width) logits}.
        """
        images = [
            (x["image"].to(self.device) - self.pixel_mean) / self.pixel_std for x in batched_inputs
        ]
        images = ImageList.from_tensors(
            images,
            self.backbone.size_divisibility,
            padding_constraints=self.backbone.padding_constraints,
        )
        features = self.backbone(images.tensor)

        targets = _pad_sem_seg(self, batched_inputs) if "sem_seg" in batched_inputs[0] else None
        results, losses = self.sem_seg_head(features, targets)
        if self.training:
            return losses

        return [
            {
                "sem_seg": sem_seg_postprocess(
                    result, size, inp.get("height", size[0]), inp.get("width", size[1])
                )
            }
            for result, inp, size in zip(results, batched_inputs, images.image_sizes)
        ]


def build_sem_seg_head(cfg, input_shape):
    return SEM_SEG_HEADS_REGISTRY.get(cfg.MODEL.SEM_SEG_HEAD.NAME)(cfg, input_shape)


@SEM_SEG_HEADS_REGISTRY.register()
class SemSegFPNHead(nn.Module):
    """
    Brings every input feature to common_stride with 3x3 convs and 2x upsamplings, sums
    them and predicts the classes with a 1x1 conv.
    """

    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        num_classes: int,
        conv_dims: int,
        common_stride: int,
        loss_weight: float = 1.0,
        norm: Optional[Union[str, Callable]] = None,
        ignore_value: int = -1,
    ):
        super().__init__()
        shapes = sorted(input_shape.items(), key=lambda item: item[1].stride)
        if not len(shapes):
            raise ValueError("SemSegFPNHead(input_shape=) cannot be empty!")
        self.in_features = [name for name, _ in shapes]
        self.ignore_value = ignore_value
        self.common_stride = common_stride
        self.loss_weight = loss_weight

        self.scale_heads = []
        for name, shape in shapes:
            ops = []
            in_dim = shape.channels
            for _ in range(max(1, int(np.log2(shape.stride) - np.log2(common_stride)))):
                conv = Conv2d(
                    in_dim,
                    conv_dims,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=not norm,
                    norm=get_norm(norm, conv_dims),
                    activation=F.relu,
                )
                weight_init.c2_msra_fill(conv)
                ops.append(conv)
                if shape.stride != common_stride:
                    ops.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
                in_dim = conv_dims
            self.scale_heads.append(nn.Sequential(*ops))
            self.add_module(name, self.scale_heads[-1])
        self.predictor = Conv2d(conv_dims, num_classes, kernel_size=1, stride=1, padding=0)
        weight_init.c2_msra_fill(self.predictor)

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        head = cfg.MODEL.SEM_SEG_HEAD
        return {
            "input_shape": {k: v for k, v in input_shape.items() if k in head.IN_FEATURES},
            "ignore_value": head.IGNORE_VALUE,
            "num_classes": head.NUM_CLASSES,
            "conv_dims": head.CONVS_DIM,
            "common_stride": head.COMMON_STRIDE,
            "norm": head.NORM,
            "loss_weight": head.LOSS_WEIGHT,
        }

    def forward(self, features, targets=None):
        """Returns (None, losses) in training, else ((N, K, H, W) logits at stride 1, {})."""
        x = self.layers(features)
        if self.training:
            return None, self.losses(x, targets)
        else:
            x = F.interpolate(
                x, scale_factor=self.common_stride, mode="bilinear", align_corners=False
            )
            return x, {}

    def layers(self, features):
        """Returns the (N, K, H, W) logits at common_stride."""
        for i, f in enumerate(self.in_features):
            if i == 0:
                x = self.scale_heads[i](features[f])
            else:
                x = x + self.scale_heads[i](features[f])
        return self.predictor(x)

    def losses(self, predictions, targets):
        # in float32: interpolate lacks half precision support on some devices
        predictions = F.interpolate(
            predictions.float(),
            scale_factor=self.common_stride,
            mode="bilinear",
            align_corners=False,
        )
        loss = F.cross_entropy(
            predictions, targets, reduction="mean", ignore_index=self.ignore_value
        )
        return {"loss_sem_seg": loss * self.loss_weight}
