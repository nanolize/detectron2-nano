"""Scenarios for the Keypoint R-CNN heads (one input each, nothing asserted)."""
import torch

from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling.roi_heads import (
    BaseKeypointRCNNHead,
    KRCNNConvDeconvUpsampleHead,
    build_keypoint_head,
)
from detectron2.structures import Boxes, Instances, Keypoints
from detectron2.utils.events import EventStorage


class IdentityKeypointHead(BaseKeypointRCNNHead):
    def layers(self, x):
        return x


def fill_parameters(module, value):
    with torch.no_grad():
        for param in module.parameters():
            param.fill_(value)


def ramp_logits(num, channels, side):
    count = num * channels * side * side
    values = (torch.arange(count, dtype=torch.float32) * 5) % 11 - 4.0
    return values.reshape(num, channels, side, side)


def gt_instances(boxes, keypoints):
    n = len(boxes)
    return Instances(
        (16, 16),
        proposal_boxes=Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(n, 4)),
        gt_keypoints=Keypoints(torch.tensor(keypoints, dtype=torch.float32)),
    )


def pred_instances(boxes):
    n = len(boxes)
    return Instances(
        (16, 16), pred_boxes=Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(n, 4))
    )


def rounded(tensor):
    return [round(v, 3) for v in tensor.flatten().tolist()]


TWO_INSTANCES = [
    [[1.0, 1.0, 2.0], [7.9, 7.9, 1.0], [3.0, 5.0, 0.0]],
    [[5.0, 9.0, 2.0], [12.0, 3.0, 2.0], [9.5, 8.5, 1.0]],
]
TWO_BOXES = [[0.0, 0.0, 8.0, 8.0], [4.0, 2.0, 12.0, 10.0]]


def scenario_loss_visible_normalizer_two_instances():
    head = IdentityKeypointHead(num_keypoints=3, loss_normalizer="visible")
    with EventStorage():
        out = head(ramp_logits(2, 3, 4), [gt_instances(TWO_BOXES, TWO_INSTANCES)])
    return {k: round(v.item(), 3) for k, v in out.items()}


def scenario_loss_default_normalizer_two_images():
    head = IdentityKeypointHead(num_keypoints=3)
    instances = [
        gt_instances(TWO_BOXES[:1], TWO_INSTANCES[:1]),
        gt_instances(TWO_BOXES[1:], TWO_INSTANCES[1:]),
    ]
    with EventStorage():
        out = head(ramp_logits(2, 3, 4), instances)
    return {k: round(v.item(), 3) for k, v in out.items()}


def scenario_loss_float_normalizer_and_weight():
    head = IdentityKeypointHead(num_keypoints=3, loss_weight=0.25, loss_normalizer=6.0)
    with EventStorage():
        out = head(ramp_logits(2, 3, 4), [gt_instances(TWO_BOXES, TWO_INSTANCES)])
    return {k: round(v.item(), 3) for k, v in out.items()}


def scenario_loss_zero_float_normalizer():
    head = IdentityKeypointHead(num_keypoints=3, loss_normalizer=0.0)
    with EventStorage():
        out = head(ramp_logits(2, 3, 4), [gt_instances(TWO_BOXES, TWO_INSTANCES)])
    return str(out["loss_keypoint"].item())


def scenario_loss_visible_keypoints_outside_event_storage():
    head = IdentityKeypointHead(num_keypoints=3, loss_normalizer="visible")
    out = head(ramp_logits(2, 3, 4), [gt_instances(TWO_BOXES, TWO_INSTANCES)])
    return {k: round(v.item(), 3) for k, v in out.items()}


def scenario_loss_no_visible_keypoint_outside_event_storage():
    head = IdentityKeypointHead(num_keypoints=1)
    return head(ramp_logits(1, 1, 4), [gt_instances(TWO_BOXES[:1], [[[1.0, 1.0, 0.0]]])])


def scenario_loss_no_visible_keypoint_twice_counter_difference():
    head = IdentityKeypointHead(num_keypoints=1)
    instances = [gt_instances(TWO_BOXES[:1], [[[1.0, 1.0, 0.0]]])]
    with EventStorage() as storage:
        first = head(ramp_logits(1, 1, 4), instances)["loss_keypoint"].item()
        count_first = storage.latest()["kpts_num_skipped_batches"][0]
        second = head(ramp_logits(1, 1, 4), instances)["loss_keypoint"].item()
        count_second = storage.latest()["kpts_num_skipped_batches"][0]
        hints = storage.smoothing_hints()
    return {"losses": [first, second], "difference": count_second - count_first, "hints": hints}


def scenario_loss_instances_without_gt_keypoints():
    head = IdentityKeypointHead(num_keypoints=1)
    instances = Instances((16, 16), proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, 8.0, 8.0]])))
    with EventStorage():
        return head(ramp_logits(1, 1, 4), [instances])


def scenario_inference_two_boxes_ramp_heatmaps():
    head = IdentityKeypointHead(num_keypoints=3)
    head.eval()
    out = head(ramp_logits(2, 3, 4), [pred_instances(TWO_BOXES)])
    return {
        "fields": sorted(out[0].get_fields()),
        "keypoints_shape": list(out[0].pred_keypoints.shape),
        "keypoints": rounded(out[0].pred_keypoints),
        "heatmaps_shape": list(out[0].pred_keypoint_heatmaps.shape),
    }


def scenario_inference_fractional_and_tiny_boxes_two_images():
    head = IdentityKeypointHead(num_keypoints=2)
    head.eval()
    first = pred_instances([[1.5, 2.5, 7.25, 5.0]])
    second = pred_instances([[3.0, 3.0, 3.2, 3.4], [0.0, 0.0, 16.0, 2.0]])
    out = head(ramp_logits(3, 2, 4), [first, second])
    return [rounded(inst.pred_keypoints) for inst in out]


def scenario_inference_instances_without_pred_boxes():
    head = IdentityKeypointHead(num_keypoints=1)
    head.eval()
    return head(ramp_logits(1, 1, 4), [Instances((16, 16), scores=torch.tensor([0.5]))])


def scenario_base_head_integer_loss_normalizer():
    return BaseKeypointRCNNHead(num_keypoints=2, loss_normalizer=3)


def scenario_base_head_unknown_string_loss_normalizer():
    return BaseKeypointRCNNHead(num_keypoints=2, loss_normalizer="images")


def scenario_conv_deconv_parameter_shapes_three_convs():
    head = KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=2), num_keypoints=3, conv_dims=(4, 6, 8))
    return {
        "children": [name for name, child in head.named_children()],
        "shapes": [(name, list(value.shape)) for name, value in head.state_dict().items()],
        "up_scale": head.up_scale,
    }


def scenario_conv_deconv_layers_constant_weights_gradient_input():
    head = KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=2), num_keypoints=2, conv_dims=(3,))
    fill_parameters(head, 0.3)
    x = torch.arange(2 * 2 * 2, dtype=torch.float32).reshape(1, 2, 2, 2) * 0.37 - 0.71
    out = head.layers(x)
    return {"shape": list(out.shape), "values": rounded(out)}


def scenario_conv_deconv_training_loss_constant_weights():
    head = KRCNNConvDeconvUpsampleHead(
        ShapeSpec(channels=2), num_keypoints=3, conv_dims=(3,), loss_normalizer="visible"
    )
    fill_parameters(head, 0.1)
    x = torch.arange(2 * 2 * 2 * 2, dtype=torch.float32).reshape(2, 2, 2, 2) - 4.0
    with EventStorage():
        out = head(x, [gt_instances(TWO_BOXES, TWO_INSTANCES)])
    return {k: round(v.item(), 3) for k, v in out.items()}


def scenario_conv_deconv_inference_constant_weights():
    head = KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=2), num_keypoints=2, conv_dims=(3,))
    fill_parameters(head, 0.1)
    head.eval()
    x = torch.arange(2 * 2 * 2 * 2, dtype=torch.float32).reshape(2, 2, 2, 2) - 4.0
    out = head(x, [pred_instances(TWO_BOXES[:1]), pred_instances(TWO_BOXES[1:])])
    return [
        {
            "keypoints": rounded(inst.pred_keypoints),
            "heatmaps_shape": list(inst.pred_keypoint_heatmaps.shape),
        }
        for inst in out
    ]


def scenario_conv_deconv_from_config_default_cfg():
    cfg = get_cfg()
    ret = KRCNNConvDeconvUpsampleHead.from_config(cfg, ShapeSpec(channels=256, height=14))
    return sorted((key, repr(value)) for key, value in ret.items())


def scenario_conv_deconv_from_config_static_normalizer():
    cfg = get_cfg()
    cfg.MODEL.ROI_KEYPOINT_HEAD.NORMALIZE_LOSS_BY_VISIBLE_KEYPOINTS = False
    cfg.MODEL.ROI_KEYPOINT_HEAD.CONV_DIMS = (16, 8)
    cfg.MODEL.ROI_KEYPOINT_HEAD.LOSS_WEIGHT = 2.5
    ret = KRCNNConvDeconvUpsampleHead.from_config(cfg, ShapeSpec(channels=8))
    return sorted((key, repr(value)) for key, value in ret.items())


def scenario_build_keypoint_head_small_conv_dims():
    cfg = get_cfg()
    cfg.MODEL.ROI_KEYPOINT_HEAD.CONV_DIMS = (8, 8)
    head = build_keypoint_head(cfg, ShapeSpec(channels=4, height=14, width=14))
    return {
        "class": head.__class__.__name__,
        "shapes": [(name, list(value.shape)) for name, value in head.state_dict().items()],
        "num_keypoints": head.num_keypoints,
        "loss_weight": head.loss_weight,
        "loss_normalizer": head.loss_normalizer,
        "training": head.training,
    }


def scenario_build_keypoint_head_unregistered_name():
    cfg = get_cfg()
    cfg.MODEL.ROI_KEYPOINT_HEAD.NAME = "NoSuchKeypointHead"
    return build_keypoint_head(cfg, ShapeSpec(channels=4))
