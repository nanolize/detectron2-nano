"""Scenarios for the Mask R-CNN mask heads (one input each, nothing asserted)."""
import torch

from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling.roi_heads import (
    BaseMaskRCNNHead,
    MaskRCNNConvUpsampleHead,
    build_mask_head,
)
from detectron2.structures import BitMasks, Boxes, Instances, PolygonMasks
from detectron2.utils.events import EventStorage


class IdentityMaskHead(BaseMaskRCNNHead):
    def layers(self, x):
        return x


def fill_parameters(module, value):
    with torch.no_grad():
        for param in module.parameters():
            param.fill_(value)


def ramp_logits(num, channels, side):
    count = num * channels * side * side
    values = torch.arange(count, dtype=torch.float32) % 7 - 3.0
    return values.reshape(num, channels, side, side)


def diagonal_mask(side):
    rows = torch.arange(side).reshape(side, 1)
    cols = torch.arange(side).reshape(1, side)
    return cols >= rows


def gt_instances(boxes, classes, side=8):
    n = len(boxes)
    return Instances(
        (side, side),
        proposal_boxes=Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(n, 4)),
        gt_masks=BitMasks(torch.stack([diagonal_mask(side)] * n)),
        gt_classes=torch.tensor(classes, dtype=torch.int64),
    )


def rounded_stats(storage):
    return {name: round(value[0], 6) for name, value in sorted(storage.latest().items())}


def scenario_loss_two_classes_boxes_inside_diagonal_mask():
    head = IdentityMaskHead()
    instances = gt_instances([[0.0, 0.0, 8.0, 8.0], [2.0, 0.0, 6.0, 4.0]], [1, 0])
    with EventStorage() as storage:
        loss = head(ramp_logits(2, 2, 4), [instances])["loss_mask"].item()
        stats = rounded_stats(storage)
    return {"loss": round(loss, 4), "stats": stats}


def scenario_loss_class_agnostic_fractional_box():
    head = IdentityMaskHead(loss_weight=0.5)
    instances = gt_instances([[1.5, 0.5, 6.5, 7.5]], [3])
    with EventStorage() as storage:
        loss = head(ramp_logits(1, 1, 4), [instances])["loss_mask"].item()
        stats = rounded_stats(storage)
    return {"loss": round(loss, 4), "stats": stats}


def scenario_loss_polygon_triangle_gt():
    head = IdentityMaskHead()
    instances = Instances(
        (8, 8),
        proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, 8.0, 8.0]])),
        gt_masks=PolygonMasks([[[0.0, 0.0, 8.0, 0.0, 8.0, 8.0]]]),
        gt_classes=torch.tensor([0]),
    )
    with EventStorage() as storage:
        loss = head(ramp_logits(1, 1, 4), [instances])["loss_mask"].item()
        stats = rounded_stats(storage)
    return {"loss": round(loss, 4), "stats": stats}


def scenario_loss_two_images_with_vis_period_one():
    head = IdentityMaskHead(vis_period=1)
    first = gt_instances([[0.0, 0.0, 8.0, 8.0]], [0])
    second = gt_instances([[0.0, 4.0, 4.0, 8.0], [4.0, 0.0, 8.0, 4.0]], [1, 1])
    with EventStorage() as storage:
        loss = head(ramp_logits(3, 2, 2), [first, second])["loss_mask"].item()
        stats = rounded_stats(storage)
    return {"loss": round(loss, 4), "stats": stats}


def scenario_loss_called_twice_then_stepped_history():
    head = IdentityMaskHead()
    instances = gt_instances([[0.0, 0.0, 8.0, 8.0]], [0])
    with EventStorage() as storage:
        head(ramp_logits(1, 1, 4), [instances])
        storage.step()
        head(-ramp_logits(1, 1, 4), [instances])
        history = storage.history("mask_rcnn/accuracy").values()
    return [(round(value, 6), iteration) for value, iteration in history]


def scenario_loss_outside_event_storage():
    head = IdentityMaskHead()
    return head(ramp_logits(1, 1, 4), [gt_instances([[0.0, 0.0, 8.0, 8.0]], [0])])


def scenario_loss_non_square_logits():
    head = IdentityMaskHead()
    with EventStorage():
        return head(torch.zeros(1, 1, 4, 2), [gt_instances([[0.0, 0.0, 8.0, 8.0]], [0])])


def scenario_loss_instances_without_gt_classes():
    head = IdentityMaskHead()
    instances = Instances(
        (8, 8),
        proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, 8.0, 8.0]])),
        gt_masks=BitMasks(diagonal_mask(8)[None]),
    )
    with EventStorage():
        return head(ramp_logits(1, 2, 4), [instances])


def scenario_loss_instances_without_gt_masks():
    head = IdentityMaskHead()
    instances = Instances(
        (8, 8),
        proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, 8.0, 8.0]])),
        gt_classes=torch.tensor([0]),
    )
    with EventStorage():
        return head(ramp_logits(1, 2, 4), [instances])


def scenario_inference_three_classes_two_images():
    head = IdentityMaskHead()
    head.eval()
    first = Instances((8, 8), pred_classes=torch.tensor([2, 0]))
    second = Instances((8, 8), pred_classes=torch.tensor([1]))
    out = head(ramp_logits(3, 3, 2), [first, second])
    return [[round(v, 4) for v in inst.pred_masks.flatten().tolist()] for inst in out]


def scenario_inference_class_agnostic_field_names():
    head = IdentityMaskHead()
    head.eval()
    instances = Instances(
        (8, 8),
        pred_boxes=Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0]])),
        scores=torch.tensor([0.5]),
    )
    out = head(ramp_logits(1, 1, 2), [instances])
    return {
        "fields": sorted(out[0].get_fields()),
        "shape": list(out[0].pred_masks.shape),
        "dtype": str(out[0].pred_masks.dtype),
        "masks": [round(v, 4) for v in out[0].pred_masks.flatten().tolist()],
    }


def scenario_inference_instances_without_pred_classes():
    head = IdentityMaskHead()
    head.eval()
    instances = Instances((8, 8), pred_boxes=Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0]])))
    return head(ramp_logits(1, 2, 2), [instances])


def scenario_conv_upsample_empty_conv_dims():
    return MaskRCNNConvUpsampleHead(ShapeSpec(channels=2), num_classes=1, conv_dims=[])


def scenario_conv_upsample_parameter_shapes_bn_norm():
    head = MaskRCNNConvUpsampleHead(
        ShapeSpec(channels=2), num_classes=3, conv_dims=[4, 4, 6], conv_norm="BN"
    )
    return [(name, list(value.shape)) for name, value in head.state_dict().items()]


def scenario_conv_upsample_child_names_four_convs():
    head = MaskRCNNConvUpsampleHead(ShapeSpec(channels=2), num_classes=3, conv_dims=[2] * 5)
    return [name for name, child in head.named_children()]


def scenario_conv_upsample_layers_constant_weights_gradient_input():
    head = MaskRCNNConvUpsampleHead(ShapeSpec(channels=2), num_classes=2, conv_dims=[3, 2])
    fill_parameters(head, 0.1)
    x = torch.arange(2 * 3 * 3, dtype=torch.float32).reshape(1, 2, 3, 3) - 9.0
    out = head.layers(x)
    return {"shape": list(out.shape), "values": [round(v, 4) for v in out.flatten().tolist()]}


def scenario_conv_upsample_training_loss_constant_weights():
    head = MaskRCNNConvUpsampleHead(
        ShapeSpec(channels=2), num_classes=2, conv_dims=[3, 2], loss_weight=2.0
    )
    fill_parameters(head, 0.1)
    x = torch.arange(2 * 2 * 2 * 2, dtype=torch.float32).reshape(2, 2, 2, 2) - 8.0
    instances = gt_instances([[0.0, 0.0, 8.0, 8.0], [0.0, 0.0, 4.0, 4.0]], [1, 0])
    with EventStorage() as storage:
        losses = head(x, [instances])
        stats = rounded_stats(storage)
    return {"losses": {k: round(v.item(), 4) for k, v in losses.items()}, "stats": stats}


def scenario_conv_upsample_from_config_default_cfg():
    cfg = get_cfg()
    ret = MaskRCNNConvUpsampleHead.from_config(cfg, ShapeSpec(channels=256, height=14, width=14))
    return sorted((key, repr(value)) for key, value in ret.items())


def scenario_conv_upsample_from_config_agnostic_gn_three_convs():
    cfg = get_cfg()
    cfg.MODEL.ROI_MASK_HEAD.CLS_AGNOSTIC_MASK = True
    cfg.MODEL.ROI_MASK_HEAD.NORM = "GN"
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 3
    cfg.MODEL.ROI_MASK_HEAD.CONV_DIM = 32
    cfg.VIS_PERIOD = 100
    ret = MaskRCNNConvUpsampleHead.from_config(cfg, ShapeSpec(channels=8))
    return sorted((key, repr(value)) for key, value in ret.items())


def scenario_build_mask_head_default_cfg_small_dims():
    cfg = get_cfg()
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 4
    cfg.MODEL.ROI_MASK_HEAD.CONV_DIM = 8
    head = build_mask_head(cfg, ShapeSpec(channels=4, height=14, width=14))
    return {
        "class": head.__class__.__name__,
        "shapes": [(name, list(value.shape)) for name, value in head.state_dict().items()],
        "vis_period": head.vis_period,
        "loss_weight": head.loss_weight,
        "training": head.training,
    }


def scenario_build_mask_head_unregistered_name():
    cfg = get_cfg()
    cfg.MODEL.ROI_MASK_HEAD.NAME = "NoSuchMaskHead"
    return build_mask_head(cfg, ShapeSpec(channels=4))
