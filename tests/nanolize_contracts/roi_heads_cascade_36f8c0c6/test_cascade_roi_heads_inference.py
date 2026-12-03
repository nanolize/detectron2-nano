"""Inference behaviour of CascadeROIHeads built through its public constructor.

Every stage's predictor gets zero weights and a chosen bias, so that each stage
predicts the same class logits and the same box deltas for every region.  The
expected detections are then worked out by hand from the cascade's rules:
the boxes of a stage are the proposals of the next one (clipped to the image),
the class scores are averaged over the stages, the final boxes are the ones of
the last stage and the test thresholds are the ones of the last predictor.
"""

import math

import pytest
import torch

from detectron2.layers import ShapeSpec
from detectron2.modeling.box_regression import Box2BoxTransform
from detectron2.modeling.matcher import Matcher
from detectron2.modeling.poolers import ROIPooler
from detectron2.modeling.roi_heads import (
    CascadeROIHeads,
    FastRCNNConvFCHead,
    FastRCNNOutputLayers,
    StandardROIHeads,
)
from detectron2.structures import Boxes, ImageList, Instances

IMAGE_SIZE = (40, 60)  # height, width
NUM_CLASSES = 2
REG_WEIGHTS = [(10.0, 10.0, 5.0, 5.0), (20.0, 20.0, 10.0, 10.0), (30.0, 30.0, 15.0, 15.0)]


def make_predictor(reg_weights, cls_bias, box_bias, **kwargs):
    """A FastRCNNOutputLayers whose output is its bias, whatever the features are."""
    predictor = FastRCNNOutputLayers(
        ShapeSpec(channels=4),
        box2box_transform=Box2BoxTransform(weights=reg_weights),
        num_classes=NUM_CLASSES,
        cls_agnostic_bbox_reg=True,
        **kwargs,
    )
    with torch.no_grad():
        for param in predictor.parameters():
            if param.dim() == 2:
                param.zero_()
            elif param.numel() == NUM_CLASSES + 1:
                param.copy_(torch.tensor(cls_bias, dtype=torch.float32))
            else:
                assert param.numel() == 4
                param.copy_(torch.tensor(box_bias, dtype=torch.float32))
    return predictor


def make_heads(predictors, ious=(0.5, 0.6, 0.7)):
    num_stages = len(predictors)
    box_heads = [
        FastRCNNConvFCHead(ShapeSpec(channels=4, height=2, width=2), conv_dims=[], fc_dims=[4])
        for _ in range(num_stages)
    ]
    return CascadeROIHeads(
        box_in_features=["p2"],
        box_pooler=ROIPooler(
            output_size=2, scales=(0.25,), sampling_ratio=0, pooler_type="ROIAlignV2"
        ),
        box_heads=box_heads,
        box_predictors=predictors,
        proposal_matchers=[Matcher([iou], [0, 1]) for iou in ious[:num_stages]],
        num_classes=NUM_CLASSES,
        batch_size_per_image=16,
        positive_fraction=0.5,
    )


def make_inputs(boxes_per_image):
    num_images = len(boxes_per_image)
    images = ImageList(torch.zeros(num_images, 3, 40, 60), [IMAGE_SIZE] * num_images)
    features = {"p2": torch.ones(num_images, 4, 10, 15)}
    proposals = []
    for boxes in boxes_per_image:
        inst = Instances(IMAGE_SIZE)
        inst.proposal_boxes = Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4))
        inst.objectness_logits = torch.zeros(len(inst.proposal_boxes))
        proposals.append(inst)
    return images, features, proposals


def sorted_boxes(instances):
    return sorted([round(v, 3) for v in row] for row in instances.pred_boxes.tensor.tolist())


def two_stage_predictors(**last_kwargs):
    # stage 0: probabilities (0.6, 0.1, 0.3), every box moves right by its own width
    first = make_predictor(
        REG_WEIGHTS[0],
        [math.log(6.0), 0.0, math.log(3.0)],
        [10.0, 0.0, 0.0, 0.0],
        test_score_thresh=0.99,
        test_nms_thresh=0.0,
        test_topk_per_image=1,
    )
    # stage 1: probabilities (0.2, 0.2, 0.6), every box moves down by its own height
    # and becomes twice as wide
    kwargs = dict(test_score_thresh=0.25, test_nms_thresh=0.5, test_topk_per_image=100)
    kwargs.update(last_kwargs)
    last = make_predictor(
        REG_WEIGHTS[1],
        [math.log(2.0), math.log(2.0), math.log(6.0)],
        [0.0, 20.0, 10.0 * math.log(2.0), 0.0],
        **kwargs,
    )
    return [first, last]


def test_is_a_standard_roi_heads_module():
    heads = make_heads(two_stage_predictors())
    assert isinstance(heads, CascadeROIHeads)
    assert isinstance(heads, StandardROIHeads)
    assert isinstance(heads, torch.nn.Module)
    assert issubclass(CascadeROIHeads, StandardROIHeads)


def test_two_stages_refine_boxes_and_average_scores():
    heads = make_heads(two_stage_predictors()).eval()
    images, features, proposals = make_inputs([[[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]])
    with torch.no_grad():
        result = heads(images, features, proposals)

    assert isinstance(result, tuple) and len(result) == 2
    pred_instances, losses = result
    assert losses == {}
    assert len(pred_instances) == 1
    inst = pred_instances[0]
    assert isinstance(inst, Instances)
    assert inst.image_size == IMAGE_SIZE
    assert sorted(inst.get_fields().keys()) == ["pred_boxes", "pred_classes", "scores"]
    assert isinstance(inst.pred_boxes, Boxes)

    # [0,0,10,10] -> stage 0 -> [10,0,20,10] -> stage 1 -> [5,10,25,20]
    # [20,20,30,30] -> stage 0 -> [30,20,40,30] -> stage 1 -> [25,30,45,40]
    assert sorted_boxes(inst) == [[5.0, 10.0, 25.0, 20.0], [25.0, 30.0, 45.0, 40.0]]
    # class 0: (0.6 + 0.2) / 2 = 0.4 passes the last stage's threshold 0.25,
    # class 1: (0.1 + 0.2) / 2 = 0.15 does not
    assert inst.pred_classes.tolist() == [0, 0]
    assert inst.pred_classes.dtype == torch.int64
    assert inst.scores.tolist() == pytest.approx([0.4, 0.4], abs=1e-5)


def test_single_stage_uses_that_stage_alone():
    predictor = make_predictor(
        REG_WEIGHTS[0],
        [math.log(6.0), 0.0, math.log(3.0)],
        [10.0, 0.0, 0.0, 0.0],
        test_score_thresh=0.05,
    )
    heads = make_heads([predictor]).eval()
    images, features, proposals = make_inputs([[[0.0, 0.0, 10.0, 10.0]]])
    with torch.no_grad():
        pred_instances, losses = heads(images, features, proposals)
    assert losses == {}
    inst = pred_instances[0]
    # both foreground classes pass 0.05, the better one comes first
    assert inst.pred_classes.tolist() == [0, 1]
    assert inst.scores.tolist() == pytest.approx([0.6, 0.1], abs=1e-5)
    assert sorted_boxes(inst) == [[10.0, 0.0, 20.0, 10.0], [10.0, 0.0, 20.0, 10.0]]


def test_three_stages_chain_all_refinements():
    # every stage moves a box right by its own width; only with all three applied
    # one after the other does [0,0,10,10] end at [30,0,40,10]
    predictors = [
        make_predictor(REG_WEIGHTS[0], [math.log(8.0), 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]),
        make_predictor(REG_WEIGHTS[1], [math.log(2.0), 0.0, math.log(7.0)], [20.0, 0.0, 0.0, 0.0]),
        make_predictor(
            REG_WEIGHTS[2],
            [math.log(3.0), math.log(6.0), 0.0],
            [30.0, 0.0, 0.0, 0.0],
            test_score_thresh=0.3,
        ),
    ]
    heads = make_heads(predictors).eval()
    images, features, proposals = make_inputs([[[0.0, 0.0, 10.0, 10.0]]])
    with torch.no_grad():
        pred_instances, _ = heads(images, features, proposals)
    inst = pred_instances[0]
    assert sorted_boxes(inst) == [[30.0, 0.0, 40.0, 10.0]]
    # class 0: (0.8 + 0.2 + 0.3) / 3 passes the last stage's threshold 0.3,
    # class 1: (0.1 + 0.1 + 0.6) / 3 does not
    assert inst.pred_classes.tolist() == [0]
    assert inst.scores.tolist() == pytest.approx([1.3 / 3], abs=1e-5)


def test_boxes_are_clipped_between_stages_and_empty_ones_kept():
    heads = make_heads(two_stage_predictors()).eval()
    images, features, proposals = make_inputs([[[50.0, 0.0, 60.0, 10.0], [0.0, 0.0, 10.0, 10.0]]])
    with torch.no_grad():
        pred_instances, _ = heads(images, features, proposals)
    inst = pred_instances[0]
    # [50,0,60,10] -> stage 0 -> [60,0,70,10], clipped to the 60 wide image: [60,0,60,10].
    # Stage 1 doubles the width of that empty box (still 0) and moves it down:
    # [60,10,60,20].  Without the clip in between it would end at [55,10,60,20].
    # The empty box is not dropped at inference.
    assert len(inst) == 2
    assert sorted_boxes(inst) == [[5.0, 10.0, 25.0, 20.0], [60.0, 10.0, 60.0, 20.0]]
    assert inst.scores.tolist() == pytest.approx([0.4, 0.4], abs=1e-5)


def test_images_are_handled_separately_and_an_image_may_have_no_proposal():
    heads = make_heads(two_stage_predictors()).eval()
    images, features, proposals = make_inputs(
        [
            [[0.0, 0.0, 10.0, 10.0]],
            [],
            [[20.0, 20.0, 30.0, 30.0], [0.0, 0.0, 10.0, 10.0], [40.0, 0.0, 44.0, 10.0]],
        ]
    )
    with torch.no_grad():
        pred_instances, losses = heads(images, features, proposals)
    assert losses == {}
    assert [len(x) for x in pred_instances] == [1, 0, 3]
    assert sorted_boxes(pred_instances[0]) == [[5.0, 10.0, 25.0, 20.0]]
    assert pred_instances[1].pred_boxes.tensor.shape == (0, 4)
    assert pred_instances[1].scores.shape == (0,)
    assert pred_instances[1].pred_classes.shape == (0,)
    # [40,0,44,10] -> [44,0,48,10] -> centre 46, width 8 -> [42,10,50,20]
    assert sorted_boxes(pred_instances[2]) == [
        [5.0, 10.0, 25.0, 20.0],
        [25.0, 30.0, 45.0, 40.0],
        [42.0, 10.0, 50.0, 20.0],
    ]
    assert all(x.image_size == IMAGE_SIZE for x in pred_instances)


def test_score_threshold_of_the_last_stage_decides():
    images, features, proposals = make_inputs([[[0.0, 0.0, 10.0, 10.0]]])
    # averaged scores are 0.4 (class 0) and 0.15 (class 1)
    below = make_heads(two_stage_predictors(test_score_thresh=0.1)).eval()
    with torch.no_grad():
        inst = below(images, features, proposals)[0][0]
    assert inst.pred_classes.tolist() == [0, 1]
    assert inst.scores.tolist() == pytest.approx([0.4, 0.15], abs=1e-5)

    above = make_heads(two_stage_predictors(test_score_thresh=0.45)).eval()
    with torch.no_grad():
        inst = above(images, features, proposals)[0][0]
    assert len(inst) == 0
    assert inst.pred_boxes.tensor.shape == (0, 4)


def test_nms_threshold_of_the_last_stage_decides():
    # two identical proposals give two identical detections of class 0 (IoU 1)
    boxes = [[[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]]]
    images, features, proposals = make_inputs(boxes)
    suppressing = make_heads(two_stage_predictors(test_nms_thresh=0.5)).eval()
    with torch.no_grad():
        inst = suppressing(images, features, proposals)[0][0]
    assert sorted_boxes(inst) == [[5.0, 10.0, 25.0, 20.0]]

    # an IoU of 1 does not exceed a threshold of 1: both stay
    keeping = make_heads(two_stage_predictors(test_nms_thresh=1.0)).eval()
    with torch.no_grad():
        inst = keeping(images, features, proposals)[0][0]
    assert sorted_boxes(inst) == [[5.0, 10.0, 25.0, 20.0], [5.0, 10.0, 25.0, 20.0]]


def test_topk_of_the_last_stage_decides():
    boxes = [[[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0], [40.0, 0.0, 44.0, 10.0]]]
    images, features, proposals = make_inputs(boxes)
    for topk, expected in [(100, 3), (2, 2), (1, 1), (0, 0)]:
        heads = make_heads(two_stage_predictors(test_topk_per_image=topk)).eval()
        with torch.no_grad():
            inst = heads(images, features, proposals)[0][0]
        assert len(inst) == expected, topk


def test_targets_are_ignored_at_inference_and_calls_repeat():
    heads = make_heads(two_stage_predictors()).eval()
    images, features, proposals = make_inputs([[[0.0, 0.0, 10.0, 10.0]]])
    target = Instances(IMAGE_SIZE)
    target.gt_boxes = Boxes(torch.tensor([[0.0, 0.0, 10.0, 10.0]]))
    target.gt_classes = torch.tensor([1])
    with torch.no_grad():
        first, first_losses = heads(images, features, proposals, [target])
        second, second_losses = heads(images, features, proposals)
    assert first_losses == {} and second_losses == {}
    assert sorted_boxes(first[0]) == [[5.0, 10.0, 25.0, 20.0]]
    assert sorted_boxes(second[0]) == [[5.0, 10.0, 25.0, 20.0]]
    assert first[0].scores.tolist() == pytest.approx([0.4], abs=1e-5)
    assert second[0].scores.tolist() == pytest.approx([0.4], abs=1e-5)
    # the caller's proposals are left as they were
    assert proposals[0].proposal_boxes.tensor.tolist() == [[0.0, 0.0, 10.0, 10.0]]
    assert sorted(proposals[0].get_fields().keys()) == ["objectness_logits", "proposal_boxes"]
