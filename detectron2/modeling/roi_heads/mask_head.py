from typing import List

import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config.config import configurable
from detectron2.layers.batch_norm import get_norm
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.layers.wrappers import Conv2d, cat, move_device_like
from detectron2.structures.instances import Instances
from detectron2.utils.events import get_event_storage
from detectron2.utils.registry import Registry

__all__ = [
    "BaseMaskRCNNHead",
    "MaskRCNNConvUpsampleHead",
    "build_mask_head",
    "ROI_MASK_HEAD_REGISTRY",
]


ROI_MASK_HEAD_REGISTRY = Registry("ROI_MASK_HEAD")
ROI_MASK_HEAD_REGISTRY.__doc__ = """
Registry of mask heads, which predict instance masks from per-region features.
A registered object is called as `obj(cfg, input_shape)`.
"""


@torch.jit.unused
def mask_rcnn_loss(pred_mask_logits: torch.Tensor, instances: List[Instances], vis_period: int = 0):
    """pred_mask_logits: (B, C, M, M), or (B, 1, M, M) when class-agnostic; a scalar loss."""
    cls_agnostic_mask = pred_mask_logits.size(1) == 1
    mask_side_len = pred_mask_logits.size(2)
    assert mask_side_len == pred_mask_logits.size(3), "Mask prediction must be square!"

    instances = [x for x in instances if len(x)]
    if not instances:
        return pred_mask_logits.sum() * 0
    gt_masks = cat(
        [
            x.gt_masks.crop_and_resize(x.proposal_boxes.tensor, mask_side_len).to(
                device=pred_mask_logits.device
            )
            for x in instances
        ],
        dim=0,
    )

    if cls_agnostic_mask:
        pred_mask_logits = pred_mask_logits[:, 0]
    else:
        gt_classes = cat([x.gt_classes.to(dtype=torch.int64) for x in instances], dim=0)
        pred_mask_logits = pred_mask_logits[torch.arange(len(pred_mask_logits)), gt_classes]

    # rasterized masks may be bool or float
    gt_masks_bool = gt_masks if gt_masks.dtype == torch.bool else gt_masks > 0.5
    gt_masks = gt_masks.to(dtype=torch.float32)

    incorrect = (pred_mask_logits > 0.0) != gt_masks_bool
    num_positive = gt_masks_bool.sum().item()
    num_negative = gt_masks_bool.numel() - num_positive
    storage = get_event_storage()
    storage.put_scalar(
        "mask_rcnn/accuracy", 1 - incorrect.sum().item() / max(incorrect.numel(), 1.0)
    )
    storage.put_scalar(
        "mask_rcnn/false_positive",
        (incorrect & ~gt_masks_bool).sum().item() / max(num_negative, 1.0),
    )
    storage.put_scalar(
        "mask_rcnn/false_negative",
        (incorrect & gt_masks_bool).sum().item() / max(num_positive, 1.0),
    )
    if vis_period > 0 and storage.iter % vis_period == 0:
        vis_masks = torch.cat([pred_mask_logits.sigmoid(), gt_masks], axis=2)
        for idx, vis_mask in enumerate(vis_masks):
            name = f"Left: mask prediction;   Right: mask GT ({idx})"
            storage.put_image(name, torch.stack([vis_mask] * 3, axis=0))

    return F.binary_cross_entropy_with_logits(pred_mask_logits, gt_masks, reduction="mean")


def mask_rcnn_inference(pred_mask_logits: torch.Tensor, pred_instances: List[Instances]):
    """Sets pred_masks, (1, M, M) soft masks of the predicted classes, on every Instances."""
    if pred_mask_logits.size(1) == 1:
        mask_probs_pred = pred_mask_logits.sigmoid()
    else:
        num_masks = pred_mask_logits.shape[0]
        class_pred = cat([i.pred_classes for i in pred_instances])
        device = (
            class_pred.device
            if torch.jit.is_scripting()
            else ("cpu" if torch.jit.is_tracing() else class_pred.device)
        )
        indices = move_device_like(torch.arange(num_masks, device=device), class_pred)
        mask_probs_pred = pred_mask_logits[indices, class_pred][:, None].sigmoid()

    num_boxes_per_image = [len(i) for i in pred_instances]
    mask_probs_pred = mask_probs_pred.split(num_boxes_per_image, dim=0)

    for prob, instances in zip(mask_probs_pred, pred_instances):
        instances.pred_masks = prob


class BaseMaskRCNNHead(nn.Module):
    @configurable
    def __init__(self, *, loss_weight: float = 1.0, vis_period: int = 0):
        super().__init__()
        self.vis_period = vis_period
        self.loss_weight = loss_weight

    @classmethod
    def from_config(cls, cfg, input_shape):
        return {"vis_period": cfg.VIS_PERIOD}

    def forward(self, x, instances: List[Instances]):
        """Returns the losses in training, the instances with predictions in inference."""
        x = self.layers(x)
        if self.training:
            return {"loss_mask": mask_rcnn_loss(x, instances, self.vis_period) * self.loss_weight}
        else:
            mask_rcnn_inference(x, instances)
            return instances

    def layers(self, x):
        raise NotImplementedError


# A Sequential for torchscript: modules have to be added in the order forward() uses them.
@ROI_MASK_HEAD_REGISTRY.register()
class MaskRCNNConvUpsampleHead(BaseMaskRCNNHead, nn.Sequential):
    @configurable
    def __init__(self, input_shape: ShapeSpec, *, num_classes, conv_dims, conv_norm="", **kwargs):
        """conv_dims: channels of the 3x3 convs, then of the upsampling transposed conv."""
        super().__init__(**kwargs)
        assert len(conv_dims) >= 1, "conv_dims have to be non-empty!"

        self.conv_norm_relus = []
        channels = input_shape.channels
        for k, conv_dim in enumerate(conv_dims[:-1], 1):
            conv = Conv2d(
                channels,
                conv_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=not conv_norm,
                norm=get_norm(conv_norm, conv_dim),
                activation=nn.ReLU(),
            )
            self.add_module(f"mask_fcn{k}", conv)
            self.conv_norm_relus.append(conv)
            channels = conv_dim

        self.deconv = nn.ConvTranspose2d(
            channels, conv_dims[-1], kernel_size=2, stride=2, padding=0
        )
        self.add_module("deconv_relu", nn.ReLU())
        self.predictor = Conv2d(conv_dims[-1], num_classes, kernel_size=1, stride=1, padding=0)

        for layer in self.conv_norm_relus + [self.deconv]:
            weight_init.c2_msra_fill(layer)
        nn.init.normal_(self.predictor.weight, std=0.001)
        if self.predictor.bias is not None:
            nn.init.constant_(self.predictor.bias, 0)

    @classmethod
    def from_config(cls, cfg, input_shape):
        ret = super().from_config(cfg, input_shape)
        head = cfg.MODEL.ROI_MASK_HEAD
        ret.update(
            conv_dims=[head.CONV_DIM] * (head.NUM_CONV + 1),
            conv_norm=head.NORM,
            input_shape=input_shape,
            num_classes=1 if head.CLS_AGNOSTIC_MASK else cfg.MODEL.ROI_HEADS.NUM_CLASSES,
        )
        return ret

    def layers(self, x):
        for layer in self:
            x = layer(x)
        return x


def build_mask_head(cfg, input_shape):
    return ROI_MASK_HEAD_REGISTRY.get(cfg.MODEL.ROI_MASK_HEAD.NAME)(cfg, input_shape)
