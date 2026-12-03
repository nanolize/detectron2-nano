"""Scenarios of CascadeROIHeads: inputs whose results are recorded on the original.

Predictors get zero weights and fixed biases, so nothing shown depends on a random
initialisation; floating-point results are rounded to three decimals.
"""

import math
import torch

from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling.box_regression import Box2BoxTransform
from detectron2.modeling.matcher import Matcher
from detectron2.modeling.poolers import ROIPooler
from detectron2.modeling.roi_heads import (
    CascadeROIHeads,
    FastRCNNConvFCHead,
    FastRCNNOutputLayers,
    build_roi_heads,
)
from detectron2.structures import Boxes, ImageList, Instances
from detectron2.utils.events import EventStorage

IMAGE_SIZE = (40, 60)  # height, width
REG_WEIGHTS = [(10.0, 10.0, 5.0, 5.0), (20.0, 20.0, 10.0, 10.0), (30.0, 30.0, 15.0, 15.0)]
CLS_BIAS = [
    [math.log(6.0), 0.0, math.log(3.0)],
    [math.log(2.0), math.log(2.0), math.log(6.0)],
    [math.log(3.0), math.log(6.0), 0.0],
]
BOX_BIAS = [[10.0, 0.0, 0.0, 0.0], [0.0, 20.0, 10.0 * math.log(2.0), 0.0], [-15.0, 0.0, 0.0, 7.5]]


def make_predictor(stage, **kwargs):
    predictor = FastRCNNOutputLayers(
        ShapeSpec(channels=4),
        box2box_transform=Box2BoxTransform(weights=REG_WEIGHTS[stage]),
        num_classes=2,
        cls_agnostic_bbox_reg=True,
        **kwargs,
    )
    with torch.no_grad():
        for param in predictor.parameters():
            if param.dim() == 2:
                param.zero_()
            elif param.numel() == 3:
                param.copy_(torch.tensor(CLS_BIAS[stage], dtype=torch.float32))
            else:
                param.copy_(torch.tensor(BOX_BIAS[stage], dtype=torch.float32))
    return predictor


def make_parts(num_stages, **predictor_kwargs):
    box_heads = [
        FastRCNNConvFCHead(ShapeSpec(channels=4, height=2, width=2), conv_dims=[], fc_dims=[4])
        for _ in range(num_stages)
    ]
    predictors = [make_predictor(k, **predictor_kwargs) for k in range(num_stages)]
    matchers = [Matcher([iou], [0, 1]) for iou in (0.5, 0.6, 0.7)[:num_stages]]
    return box_heads, predictors, matchers


def construct(box_heads, predictors, matchers, **kwargs):
    return CascadeROIHeads(
        box_in_features=["p2"],
        box_pooler=ROIPooler(
            output_size=2, scales=(0.25,), sampling_ratio=0, pooler_type="ROIAlignV2"
        ),
        box_heads=box_heads,
        box_predictors=predictors,
        proposal_matchers=matchers,
        num_classes=2,
        batch_size_per_image=16,
        positive_fraction=0.5,
        **kwargs,
    )


def make_proposals(boxes):
    inst = Instances(IMAGE_SIZE)
    inst.proposal_boxes = Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4))
    inst.objectness_logits = torch.zeros(len(inst.proposal_boxes))
    return inst


def make_targets(boxes, classes):
    inst = Instances(IMAGE_SIZE)
    inst.gt_boxes = Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4))
    inst.gt_classes = torch.tensor(classes, dtype=torch.int64)
    return inst


def infer(heads, boxes_per_image):
    num_images = len(boxes_per_image)
    images = ImageList(torch.zeros(num_images, 3, 40, 60), [IMAGE_SIZE] * num_images)
    features = {"p2": torch.ones(num_images, 4, 10, 15)}
    with torch.no_grad():
        pred_instances, losses = heads.eval()(
            images, features, [make_proposals(b) for b in boxes_per_image]
        )
    shown = []
    for inst in pred_instances:
        rows = zip(
            inst.pred_classes.tolist(), inst.scores.tolist(), inst.pred_boxes.tensor.tolist()
        )
        shown.append(sorted([c, round(s, 3), [round(v, 3) for v in box]] for c, s, box in rows))
    return shown, losses


def train(heads, boxes, gt_boxes, gt_classes):
    images = ImageList(torch.zeros(1, 3, 40, 60), [IMAGE_SIZE])
    features = {"p2": torch.ones(1, 4, 10, 15)}
    with EventStorage() as storage:
        proposals, losses = heads(
            images, features, [make_proposals(boxes)], [make_targets(gt_boxes, gt_classes)]
        )
        scalars = {name: round(value, 3) for name, (value, _) in storage.latest().items()}
    return {
        "labels": sorted(proposals[0].gt_classes.tolist()),
        "losses": [[name, round(losses[name].item(), 3)] for name in sorted(losses)],
        "scalars": [[name, scalars[name]] for name in sorted(scalars)],
    }


def make_cfg():
    cfg = get_cfg()
    cfg.MODEL.ROI_HEADS.NAME = "CascadeROIHeads"
    cfg.MODEL.ROI_HEADS.IN_FEATURES = ["p2"]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2
    cfg.MODEL.ROI_BOX_HEAD.NAME = "FastRCNNConvFCHead"
    cfg.MODEL.ROI_BOX_HEAD.NUM_FC = 1
    cfg.MODEL.ROI_BOX_HEAD.FC_DIM = 4
    cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION = 2
    cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG = True
    return cfg


def scenario_inference_one_stage_default_thresholds():
    return infer(construct(*make_parts(1)), [[[0.0, 0.0, 10.0, 10.0], [30.0, 20.0, 40.0, 30.0]]])


def scenario_inference_two_stages_default_thresholds():
    return infer(construct(*make_parts(2)), [[[0.0, 0.0, 10.0, 10.0], [30.0, 20.0, 40.0, 30.0]]])


def scenario_inference_three_stages_default_thresholds():
    return infer(construct(*make_parts(3)), [[[0.0, 0.0, 10.0, 10.0], [30.0, 20.0, 40.0, 30.0]]])


def scenario_inference_three_stages_score_threshold_0_35():
    heads = construct(*make_parts(3, test_score_thresh=0.35))
    return infer(heads, [[[0.0, 0.0, 10.0, 10.0], [30.0, 20.0, 40.0, 30.0]]])


def scenario_inference_proposal_moved_out_of_the_image():
    return infer(construct(*make_parts(3)), [[[52.0, 30.0, 60.0, 40.0]]])


def scenario_inference_proposal_larger_than_the_image():
    return infer(construct(*make_parts(2)), [[[-20.0, -20.0, 100.0, 100.0]]])


def scenario_inference_image_without_proposals():
    return infer(construct(*make_parts(3)), [[]])


def scenario_inference_two_images_second_without_proposals():
    return infer(construct(*make_parts(2)), [[[0.0, 0.0, 10.0, 10.0]], []])


def scenario_inference_overlapping_proposals_nms():
    boxes = [[0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 11.0, 10.0], [6.0, 0.0, 16.0, 10.0]]
    return infer(construct(*make_parts(2)), [boxes])


def scenario_inference_same_call_twice():
    heads = construct(*make_parts(2))
    boxes = [[[0.0, 0.0, 10.0, 10.0]]]
    return [infer(heads, boxes), infer(heads, boxes)]


def scenario_training_two_stages_two_objects():
    heads = construct(*make_parts(2), proposal_append_gt=False)
    boxes = [
        [0.0, 0.0, 10.0, 10.0],
        [8.0, 0.0, 18.0, 10.0],
        [52.0, 0.0, 60.0, 10.0],
        [20.0, 20.0, 30.0, 40.0],
    ]
    return train(heads, boxes, [[10.0, 0.0, 20.0, 10.0], [30.0, 20.0, 40.0, 40.0]], [0, 1])


def scenario_training_three_stages_ground_truth_appended():
    heads = construct(*make_parts(3))
    boxes = [[0.0, 0.0, 10.0, 10.0], [8.0, 0.0, 18.0, 10.0], [20.0, 20.0, 30.0, 40.0]]
    return train(heads, boxes, [[10.0, 0.0, 20.0, 10.0]], [1])


def scenario_training_image_without_objects():
    heads = construct(*make_parts(3))
    return train(heads, [[0.0, 0.0, 10.0, 10.0], [8.0, 0.0, 18.0, 10.0]], [], [])


def scenario_training_no_proposals_ground_truth_appended():
    heads = construct(*make_parts(2))
    return train(heads, [], [[10.0, 0.0, 20.0, 10.0]], [0])


def scenario_training_then_inference_on_the_same_heads():
    heads = construct(*make_parts(2), proposal_append_gt=False)
    trained = train(heads, [[8.0, 0.0, 18.0, 10.0]], [[10.0, 0.0, 20.0, 10.0]], [0])
    return [trained, infer(heads, [[[8.0, 0.0, 18.0, 10.0]]])]


def scenario_constructor_with_proposal_matcher_keyword():
    return construct(*make_parts(2), proposal_matcher=Matcher([0.5], [0, 1]))


def scenario_constructor_three_heads_two_predictors():
    box_heads, predictors, matchers = make_parts(3)
    return construct(box_heads, predictors[:2], matchers)


def scenario_constructor_two_heads_three_matchers():
    box_heads, predictors, matchers = make_parts(3)
    return construct(box_heads[:2], predictors[:2], matchers)


def scenario_from_config_default_cascade_settings():
    ret = CascadeROIHeads.from_config(make_cfg(), {"p2": ShapeSpec(channels=4, stride=4)})
    quality = torch.tensor([[0.45, 0.55, 0.65, 0.75]])
    return {
        "keys": sorted(ret.keys()),
        "stages": [len(ret[k]) for k in ("box_heads", "box_predictors", "proposal_matchers")],
        "labels": [m(quality)[1].tolist() for m in ret["proposal_matchers"]],
        "plain": [
            ret["batch_size_per_image"],
            ret["positive_fraction"],
            ret["num_classes"],
            ret["proposal_append_gt"],
            ret["train_on_pred_boxes"],
            list(ret["box_in_features"]),
        ],
    }


def scenario_from_config_class_specific_regression():
    cfg = make_cfg()
    cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG = False
    return CascadeROIHeads.from_config(cfg, {"p2": ShapeSpec(channels=4, stride=4)})


def scenario_from_config_features_with_different_channels():
    cfg = make_cfg()
    cfg.MODEL.ROI_HEADS.IN_FEATURES = ["p2", "p3", "p4"]
    shapes = {
        "p2": ShapeSpec(channels=4, stride=4),
        "p3": ShapeSpec(channels=4, stride=8),
        "p4": ShapeSpec(channels=4, stride=16),
    }
    shapes["p3"] = ShapeSpec(channels=6, stride=8)
    return CascadeROIHeads.from_config(cfg, shapes)


def scenario_from_config_two_ious_three_weights():
    cfg = make_cfg()
    cfg.MODEL.ROI_BOX_CASCADE_HEAD.IOUS = (0.5, 0.6)
    return CascadeROIHeads.from_config(cfg, {"p2": ShapeSpec(channels=4, stride=4)})


def scenario_from_config_first_iou_differs_from_roi_heads_threshold():
    cfg = make_cfg()
    cfg.MODEL.ROI_BOX_CASCADE_HEAD.IOUS = (0.6, 0.7, 0.8)
    return CascadeROIHeads.from_config(cfg, {"p2": ShapeSpec(channels=4, stride=4)})


def scenario_build_roi_heads_zero_parameters_inference():
    cfg = make_cfg()
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3
    heads = build_roi_heads(cfg, {"p2": ShapeSpec(channels=4, stride=4)})
    with torch.no_grad():
        for param in heads.parameters():
            param.zero_()
    return infer(heads, [[[0.0, 0.0, 10.0, 10.0], [30.0, 20.0, 50.0, 40.0]]])
