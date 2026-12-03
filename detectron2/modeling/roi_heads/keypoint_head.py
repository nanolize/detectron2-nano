from typing import List

import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config.config import configurable
from detectron2.layers.wrappers import Conv2d, cat
from detectron2.structures.instances import Instances
from detectron2.structures.keypoints import heatmaps_to_keypoints
from detectron2.utils.events import get_event_storage
from detectron2.utils.registry import Registry

_TOTAL_SKIPPED = 0


__all__ = [
    "ROI_KEYPOINT_HEAD_REGISTRY",
    "build_keypoint_head",
    "BaseKeypointRCNNHead",
    "KRCNNConvDeconvUpsampleHead",
]


ROI_KEYPOINT_HEAD_REGISTRY = Registry("ROI_KEYPOINT_HEAD")
ROI_KEYPOINT_HEAD_REGISTRY.__doc__ = """
Registry of keypoint heads, which predict keypoints from per-region features.
A registered object is called as `obj(cfg, input_shape)`.
"""


def build_keypoint_head(cfg, input_shape):
    return ROI_KEYPOINT_HEAD_REGISTRY.get(cfg.MODEL.ROI_KEYPOINT_HEAD.NAME)(cfg, input_shape)


def keypoint_rcnn_loss(pred_keypoint_logits, instances, normalizer):
    """pred_keypoint_logits: (N, K, S, S); normalizer None divides by the visible keypoints."""
    side_len = pred_keypoint_logits.shape[2]
    heatmaps = []
    valid = []
    for x in instances:
        if len(x):
            heatmaps_per_image, valid_per_image = x.gt_keypoints.to_heatmap(
                x.proposal_boxes.tensor, side_len
            )
            heatmaps.append(heatmaps_per_image.view(-1))
            valid.append(valid_per_image.view(-1))

    if heatmaps:
        keypoint_targets = cat(heatmaps, dim=0)
        valid = torch.nonzero(cat(valid, dim=0).to(dtype=torch.uint8)).squeeze(1)

    # the cross entropy below does not accept empty tensors
    if not heatmaps or valid.numel() == 0:
        global _TOTAL_SKIPPED
        _TOTAL_SKIPPED += 1
        get_event_storage().put_scalar(
            "kpts_num_skipped_batches", _TOTAL_SKIPPED, smoothing_hint=False
        )
        return pred_keypoint_logits.sum() * 0

    N, K, H, W = pred_keypoint_logits.shape
    keypoint_loss = F.cross_entropy(
        pred_keypoint_logits.view(N * K, H * W)[valid], keypoint_targets[valid], reduction="sum"
    )
    keypoint_loss /= valid.numel() if normalizer is None else normalizer
    return keypoint_loss


def keypoint_rcnn_inference(pred_keypoint_logits: torch.Tensor, pred_instances: List[Instances]):
    """Sets pred_keypoints, (#instances, K, 3) as (x, y, score), and pred_keypoint_heatmaps."""
    bboxes_flat = cat([b.pred_boxes.tensor for b in pred_instances], dim=0)

    pred_keypoint_logits = pred_keypoint_logits.detach()
    keypoint_results = heatmaps_to_keypoints(pred_keypoint_logits, bboxes_flat.detach())
    num_instances_per_image = [len(i) for i in pred_instances]
    keypoint_results = keypoint_results[:, :, [0, 1, 3]].split(num_instances_per_image, dim=0)
    heatmap_results = pred_keypoint_logits.split(num_instances_per_image, dim=0)

    for keypoints, heatmaps, instances in zip(keypoint_results, heatmap_results, pred_instances):
        instances.pred_keypoints = keypoints
        instances.pred_keypoint_heatmaps = heatmaps


class BaseKeypointRCNNHead(nn.Module):
    @configurable
    def __init__(self, *, num_keypoints, loss_weight=1.0, loss_normalizer=1.0):
        """loss_normalizer: a float is multiplied by #images; "visible" counts visible keypoints."""
        super().__init__()
        self.num_keypoints = num_keypoints
        self.loss_weight = loss_weight
        assert loss_normalizer == "visible" or isinstance(loss_normalizer, float), loss_normalizer
        self.loss_normalizer = loss_normalizer

    @classmethod
    def from_config(cls, cfg, input_shape):
        head = cfg.MODEL.ROI_KEYPOINT_HEAD
        ret = {"loss_weight": head.LOSS_WEIGHT, "num_keypoints": head.NUM_KEYPOINTS}
        if head.NORMALIZE_LOSS_BY_VISIBLE_KEYPOINTS:
            ret["loss_normalizer"] = "visible"
        else:
            ret["loss_normalizer"] = (
                ret["num_keypoints"]
                * cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE
                * cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION
            )
        return ret

    def forward(self, x, instances: List[Instances]):
        """Returns the losses in training, the instances with predictions in inference."""
        x = self.layers(x)
        if self.training:
            num_images = len(instances)
            normalizer = (
                None if self.loss_normalizer == "visible" else num_images * self.loss_normalizer
            )
            return {
                "loss_keypoint": keypoint_rcnn_loss(x, instances, normalizer=normalizer)
                * self.loss_weight
            }
        else:
            keypoint_rcnn_inference(x, instances)
            return instances

    def layers(self, x):
        raise NotImplementedError


# A Sequential for torchscript: modules have to be added in the order forward() uses them.
@ROI_KEYPOINT_HEAD_REGISTRY.register()
class KRCNNConvDeconvUpsampleHead(BaseKeypointRCNNHead, nn.Sequential):
    """3x3 convs, a transposed conv and a 2x bilinear upsampling."""

    @configurable
    def __init__(self, input_shape, *, num_keypoints, conv_dims, **kwargs):
        """conv_dims: output channels of each conv."""
        super().__init__(num_keypoints=num_keypoints, **kwargs)

        in_channels = input_shape.channels
        for idx, layer_channels in enumerate(conv_dims, 1):
            self.add_module(
                f"conv_fcn{idx}", Conv2d(in_channels, layer_channels, 3, stride=1, padding=1)
            )
            self.add_module(f"conv_fcn_relu{idx}", nn.ReLU())
            in_channels = layer_channels

        self.score_lowres = nn.ConvTranspose2d(in_channels, num_keypoints, 4, stride=2, padding=1)
        self.up_scale = 2.0

        for name, param in self.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                # what Caffe2's MSRAFill does
                nn.init.kaiming_normal_(param, mode="fan_out", nonlinearity="relu")

    @classmethod
    def from_config(cls, cfg, input_shape):
        ret = super().from_config(cfg, input_shape)
        ret["input_shape"] = input_shape
        ret["conv_dims"] = cfg.MODEL.ROI_KEYPOINT_HEAD.CONV_DIMS
        return ret

    def layers(self, x):
        for layer in self:
            x = layer(x)
        x = F.interpolate(x, scale_factor=self.up_scale, mode="bilinear", align_corners=False)
        return x
