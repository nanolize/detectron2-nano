"""Training behaviour of CascadeROIHeads built through its public constructor.

Every stage's predictor gets zero weights and a chosen bias, so each stage
predicts the same logits and box deltas for every region and the losses of a
stage follow by hand from the labels that stage gives its proposals.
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
)
from detectron2.structures import Boxes, ImageList, Instances
from detectron2.utils.events import EventStorage

IMAGE_SIZE = (40, 60)  # height, width
NUM_CLASSES = 2
REG_WEIGHTS = [(10.0, 10.0, 5.0, 5.0), (20.0, 20.0, 10.0, 10.0), (30.0, 30.0, 15.0, 15.0)]

# stage 0: probabilities (0.6, 0.1, 0.3); stage 1: (0.2, 0.2, 0.6)
CLS_BIAS = [[math.log(6.0), 0.0, math.log(3.0)], [math.log(2.0), math.log(2.0), math.log(6.0)]]
# stage 0 moves every box right by its own width (delta 10 / weight 10)
BOX_BIAS = [[10.0, 0.0, 0.0, 0.0], [1.0, -2.0, 0.5, 0.0]]


def make_predictor(reg_weights, cls_bias=None, box_bias=None):
    predictor = FastRCNNOutputLayers(
        ShapeSpec(channels=4),
        box2box_transform=Box2BoxTransform(weights=reg_weights),
        num_classes=NUM_CLASSES,
        cls_agnostic_bbox_reg=True,
    )
    if cls_bias is not None:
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


def make_box_head():
    return FastRCNNConvFCHead(ShapeSpec(channels=4, height=2, width=2), conv_dims=[], fc_dims=[4])


def make_pooler():
    return ROIPooler(output_size=2, scales=(0.25,), sampling_ratio=0, pooler_type="ROIAlignV2")


def make_heads(predictors, box_heads=None, ious=(0.5, 0.6, 0.7), **kwargs):
    num_stages = len(predictors)
    if box_heads is None:
        box_heads = [make_box_head() for _ in range(num_stages)]
    return CascadeROIHeads(
        box_in_features=["p2"],
        box_pooler=make_pooler(),
        box_heads=box_heads,
        box_predictors=predictors,
        proposal_matchers=[Matcher([iou], [0, 1]) for iou in ious[:num_stages]],
        num_classes=NUM_CLASSES,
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


def make_images(num_images=1):
    return ImageList(torch.zeros(num_images, 3, 40, 60), [IMAGE_SIZE] * num_images)


# One image with two objects and four proposals.
#                      stage 0 (IoU 0.5)         after stage 0        stage 1 (IoU 0.6)
# [0,0,10,10]          background                [10,0,20,10]         class 0 (IoU 1)
# [8,0,18,10]          class 0 (IoU 2/3)         [18,0,28,10]         background (IoU 1/9)
# [52,0,60,10]         background                [60,0,60,10] empty   dropped
# [20,20,30,40]        background                [30,20,40,40]        class 1 (IoU 1)
GT_BOXES = [[10.0, 0.0, 20.0, 10.0], [30.0, 20.0, 40.0, 40.0]]
GT_CLASSES = [0, 1]
PROPOSALS = [
    [0.0, 0.0, 10.0, 10.0],
    [8.0, 0.0, 18.0, 10.0],
    [52.0, 0.0, 60.0, 10.0],
    [20.0, 20.0, 30.0, 40.0],
]


def run_two_stage_training(proposal_append_gt=False):
    heads = make_heads(
        [make_predictor(REG_WEIGHTS[k], CLS_BIAS[k], BOX_BIAS[k]) for k in range(2)],
        proposal_append_gt=proposal_append_gt,
    )
    assert heads.training
    features = {"p2": torch.ones(1, 4, 10, 15)}
    with EventStorage() as storage:
        result = heads(
            make_images(),
            features,
            [make_proposals(PROPOSALS)],
            [make_targets(GT_BOXES, GT_CLASSES)],
        )
        latest = {name: value for name, (value, _) in storage.latest().items()}
    return result, latest


def test_training_returns_sampled_proposals_and_losses_of_every_stage():
    result, _ = run_two_stage_training()
    assert isinstance(result, tuple) and len(result) == 2
    proposals, losses = result
    assert sorted(losses.keys()) == [
        "loss_box_reg_stage0",
        "loss_box_reg_stage1",
        "loss_cls_stage0",
        "loss_cls_stage1",
    ]
    for value in losses.values():
        assert isinstance(value, torch.Tensor)
        assert value.dim() == 0

    # the proposals returned are the first stage's: the given boxes with their labels
    assert len(proposals) == 1
    inst = proposals[0]
    assert isinstance(inst, Instances)
    assert inst.image_size == IMAGE_SIZE
    assert inst.has("gt_classes") and inst.has("gt_boxes") and inst.has("proposal_boxes")
    labelled = sorted(
        (tuple(box), cls)
        for box, cls in zip(inst.proposal_boxes.tensor.tolist(), inst.gt_classes.tolist())
    )
    assert labelled == [
        ((0.0, 0.0, 10.0, 10.0), 2),
        ((8.0, 0.0, 18.0, 10.0), 0),
        ((20.0, 20.0, 30.0, 40.0), 2),
        ((52.0, 0.0, 60.0, 10.0), 2),
    ]


def test_training_losses_follow_each_stage_own_labels():
    (_, losses), _ = run_two_stage_training()
    # stage 0: labels (2, 0, 2, 2) under probabilities (0.6, 0.1, 0.3)
    assert losses["loss_cls_stage0"].item() == pytest.approx(
        -(math.log(0.6) + 3 * math.log(0.3)) / 4, abs=1e-5
    )
    # stage 0 regression: the one foreground box [8,0,18,10] has to reach [10,0,20,10],
    # a target of (2, 0, 0, 0) against the predicted (10, 0, 0, 0); 8 / 4 proposals
    assert losses["loss_box_reg_stage0"].item() == pytest.approx(2.0, abs=1e-5)
    # stage 1: three proposals left with labels (0, 2, 1) under (0.2, 0.2, 0.6)
    assert losses["loss_cls_stage1"].item() == pytest.approx(
        -(math.log(0.2) + math.log(0.6) + math.log(0.2)) / 3, abs=1e-5
    )
    # stage 1 regression: both foreground boxes sit on their objects (targets 0),
    # predicted (1, -2, 0.5, 0): 2 * 3.5 / 3 proposals
    assert losses["loss_box_reg_stage1"].item() == pytest.approx(7.0 / 3, abs=1e-5)


def test_training_logs_sample_counts_and_accuracy_per_stage():
    _, latest = run_two_stage_training()
    # first stage, counted by the proposal sampling
    assert latest["roi_head/num_fg_samples"] == pytest.approx(1.0)
    assert latest["roi_head/num_bg_samples"] == pytest.approx(3.0)
    # second stage: the box that became empty is gone, two of three are foreground
    assert latest["stage1/roi_head/num_fg_samples"] == pytest.approx(2.0)
    assert latest["stage1/roi_head/num_bg_samples"] == pytest.approx(1.0)
    # stage 0 predicts class 0 everywhere: right for 1 of 4, and for its one foreground
    assert latest["stage0/fast_rcnn/cls_accuracy"] == pytest.approx(0.25)
    assert latest["stage0/fast_rcnn/fg_cls_accuracy"] == pytest.approx(1.0)
    assert latest["stage0/fast_rcnn/false_negative"] == pytest.approx(0.0)
    # stage 1 predicts background everywhere: right for 1 of 3, both foregrounds missed
    assert latest["stage1/fast_rcnn/cls_accuracy"] == pytest.approx(1.0 / 3)
    assert latest["stage1/fast_rcnn/fg_cls_accuracy"] == pytest.approx(0.0)
    assert latest["stage1/fast_rcnn/false_negative"] == pytest.approx(1.0)


def test_training_with_ground_truth_appended_to_proposals():
    (proposals, losses), latest = run_two_stage_training(proposal_append_gt=True)
    # the two objects join the four proposals as foreground of the first stage
    assert len(proposals[0]) == 6
    assert sorted(proposals[0].gt_classes.tolist()) == [0, 0, 1, 2, 2, 2]
    assert latest["roi_head/num_fg_samples"] == pytest.approx(3.0)
    assert latest["roi_head/num_bg_samples"] == pytest.approx(3.0)
    # stage 0 moves them off their objects: [10,0,20,10] -> [20,0,30,10] and
    # [30,20,40,40] -> [40,20,50,40], background for the second stage
    assert latest["stage1/roi_head/num_fg_samples"] == pytest.approx(2.0)
    assert latest["stage1/roi_head/num_bg_samples"] == pytest.approx(3.0)
    # labels (0, 0, 1, 2, 2, 2) under (0.6, 0.1, 0.3)
    assert losses["loss_cls_stage0"].item() == pytest.approx(
        -(2 * math.log(0.6) + math.log(0.1) + 3 * math.log(0.3)) / 6, abs=1e-5
    )
    # targets (2,0,0,0), (0,0,0,0), (0,0,0,0) against (10,0,0,0): (8 + 10 + 10) / 6
    assert losses["loss_box_reg_stage0"].item() == pytest.approx(28.0 / 6, abs=1e-5)
    # labels (0, 1, 2, 2, 2) under (0.2, 0.2, 0.6)
    assert losses["loss_cls_stage1"].item() == pytest.approx(
        -(2 * math.log(0.2) + 3 * math.log(0.6)) / 5, abs=1e-5
    )
    assert losses["loss_box_reg_stage1"].item() == pytest.approx(7.0 / 5, abs=1e-5)


def test_sample_counts_are_averaged_over_images():
    heads = make_heads(
        [make_predictor(REG_WEIGHTS[k], CLS_BIAS[k], BOX_BIAS[k]) for k in range(2)],
        proposal_append_gt=False,
    )
    features = {"p2": torch.ones(2, 4, 10, 15)}
    with EventStorage() as storage:
        proposals, losses = heads(
            make_images(2),
            features,
            [make_proposals(PROPOSALS), make_proposals(PROPOSALS[:1])],
            [make_targets(GT_BOXES, GT_CLASSES), make_targets(GT_BOXES[:1], GT_CLASSES[:1])],
        )
        latest = {name: value for name, (value, _) in storage.latest().items()}
    assert [len(p) for p in proposals] == [4, 1]
    # image 0: 2 foreground, 1 background; image 1: [0,0,10,10] -> [10,0,20,10], foreground
    assert latest["stage1/roi_head/num_fg_samples"] == pytest.approx(1.5)
    assert latest["stage1/roi_head/num_bg_samples"] == pytest.approx(0.5)
    # the losses are means over the proposals of both images
    assert losses["loss_cls_stage0"].item() == pytest.approx(
        -(math.log(0.6) + 4 * math.log(0.3)) / 5, abs=1e-5
    )
    assert losses["loss_box_reg_stage0"].item() == pytest.approx(8.0 / 5, abs=1e-5)
    assert losses["loss_cls_stage1"].item() == pytest.approx(
        -(3 * math.log(0.2) + math.log(0.6)) / 4, abs=1e-5
    )
    assert losses["loss_box_reg_stage1"].item() == pytest.approx(3 * 3.5 / 4, abs=1e-5)


def test_training_on_an_image_without_objects():
    heads = make_heads([make_predictor(REG_WEIGHTS[k], CLS_BIAS[k], BOX_BIAS[k]) for k in range(2)])
    features = {"p2": torch.ones(1, 4, 10, 15)}
    with EventStorage() as storage:
        proposals, losses = heads(
            make_images(),
            features,
            [make_proposals(PROPOSALS[:2])],
            [make_targets([], [])],
        )
        latest = {name: value for name, (value, _) in storage.latest().items()}
    assert proposals[0].gt_classes.tolist() == [2, 2]
    assert latest["stage1/roi_head/num_fg_samples"] == pytest.approx(0.0)
    assert latest["stage1/roi_head/num_bg_samples"] == pytest.approx(2.0)
    assert sorted(losses.keys()) == [
        "loss_box_reg_stage0",
        "loss_box_reg_stage1",
        "loss_cls_stage0",
        "loss_cls_stage1",
    ]
    # everything is background in both stages
    assert losses["loss_cls_stage0"].item() == pytest.approx(-math.log(0.3), abs=1e-5)
    assert losses["loss_cls_stage1"].item() == pytest.approx(-math.log(0.6), abs=1e-5)
    assert losses["loss_box_reg_stage0"].item() == 0.0
    assert losses["loss_box_reg_stage1"].item() == 0.0


def test_single_stage_training_has_only_stage0_losses():
    heads = make_heads(
        [make_predictor(REG_WEIGHTS[0], CLS_BIAS[0], BOX_BIAS[0])], proposal_append_gt=False
    )
    features = {"p2": torch.ones(1, 4, 10, 15)}
    with EventStorage() as storage:
        _, losses = heads(
            make_images(),
            features,
            [make_proposals(PROPOSALS)],
            [make_targets(GT_BOXES, GT_CLASSES)],
        )
        names = sorted(storage.latest().keys())
    assert sorted(losses.keys()) == ["loss_box_reg_stage0", "loss_cls_stage0"]
    assert losses["loss_cls_stage0"].item() == pytest.approx(
        -(math.log(0.6) + 3 * math.log(0.3)) / 4, abs=1e-5
    )
    assert losses["loss_box_reg_stage0"].item() == pytest.approx(2.0, abs=1e-5)
    assert "stage0/fast_rcnn/cls_accuracy" in names
    assert [n for n in names if n.startswith("stage1/")] == []


def test_three_stage_training_uses_one_matcher_per_stage():
    # no stage moves a box.  A proposal with IoU 0.65 is foreground for the matchers
    # at 0.5 and 0.6 and background for the one at 0.7.
    predictors = [
        make_predictor(REG_WEIGHTS[k], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]) for k in range(3)
    ]
    heads = make_heads(predictors, proposal_append_gt=False)
    features = {"p2": torch.ones(1, 4, 10, 15)}
    with EventStorage() as storage:
        _, losses = heads(
            make_images(),
            features,
            # IoU with [0,0,20,20]: 13 * 20 / 400 = 0.65, and 11 * 20 / 400 = 0.55
            [make_proposals([[0.0, 0.0, 13.0, 20.0], [0.0, 0.0, 11.0, 20.0]])],
            [make_targets([[0.0, 0.0, 20.0, 20.0]], [1])],
        )
        latest = {name: value for name, (value, _) in storage.latest().items()}
    assert sorted(losses.keys()) == [
        "loss_box_reg_stage0",
        "loss_box_reg_stage1",
        "loss_box_reg_stage2",
        "loss_cls_stage0",
        "loss_cls_stage1",
        "loss_cls_stage2",
    ]
    assert latest["roi_head/num_fg_samples"] == pytest.approx(2.0)
    assert latest["roi_head/num_bg_samples"] == pytest.approx(0.0)
    assert latest["stage1/roi_head/num_fg_samples"] == pytest.approx(1.0)
    assert latest["stage1/roi_head/num_bg_samples"] == pytest.approx(1.0)
    assert latest["stage2/roi_head/num_fg_samples"] == pytest.approx(0.0)
    assert latest["stage2/roi_head/num_bg_samples"] == pytest.approx(2.0)
    for stage in range(3):
        # uniform probabilities over three classes
        assert losses["loss_cls_stage{}".format(stage)].item() == pytest.approx(
            math.log(3.0), abs=1e-5
        )
    # targets of [0,0,13,20] and [0,0,11,20] towards [0,0,20,20], before the weights:
    # (dx, dw) = (3.5 / 13, log(20 / 13)) and (4.5 / 11, log(20 / 11))
    wide = (3.5 / 13, math.log(20.0 / 13))
    narrow = (4.5 / 11, math.log(20.0 / 11))
    # stage 0, weights (10, 5): both are foreground, mean over 2 proposals
    assert losses["loss_box_reg_stage0"].item() == pytest.approx(
        (10 * wide[0] + 5 * wide[1] + 10 * narrow[0] + 5 * narrow[1]) / 2, abs=1e-4
    )
    # stage 1, weights (20, 10): only the wider one is foreground
    assert losses["loss_box_reg_stage1"].item() == pytest.approx(
        (20 * wide[0] + 10 * wide[1]) / 2, abs=1e-4
    )
    assert losses["loss_box_reg_stage2"].item() == 0.0


def filled(module, offset):
    """Give every parameter of a module fixed values that depend on its shape only."""
    with torch.no_grad():
        for param in module.parameters():
            values = torch.sin(torch.arange(param.numel(), dtype=torch.float32) * 0.7 + offset)
            param.copy_(values.reshape(param.shape) * 0.5)
    return module


@pytest.mark.parametrize("num_stages", [1, 2, 3])
def test_feature_gradient_is_scaled_by_one_over_the_number_of_stages(num_stages):
    # Only stage 0 has weights; the later predictors are all zero and pass no gradient
    # to the features.  The gradient that reaches the features is then the one of the
    # stage 0 losses, scaled down by the number of stages.
    head0 = filled(make_box_head(), 0.3)
    predictor0 = filled(make_predictor(REG_WEIGHTS[0]), 1.1)
    predictors = [predictor0] + [
        make_predictor(REG_WEIGHTS[k], CLS_BIAS[1], BOX_BIAS[1]) for k in range(1, num_stages)
    ]
    box_heads = [head0] + [make_box_head() for _ in range(1, num_stages)]
    heads = make_heads(predictors, box_heads=box_heads, proposal_append_gt=False)

    values = torch.cos(torch.arange(4 * 10 * 15, dtype=torch.float32) * 0.37)
    feature = values.reshape(1, 4, 10, 15).clone().requires_grad_(True)
    with EventStorage():
        proposals, losses = heads(
            make_images(),
            {"p2": feature},
            [make_proposals(PROPOSALS)],
            [make_targets(GT_BOXES, GT_CLASSES)],
        )
        stage0_loss = losses["loss_cls_stage0"] + losses["loss_box_reg_stage0"]
        sum(losses.values()).backward()
        cascade_grad = feature.grad.clone()

        # the same stage 0 computation with the public parts, without the cascade
        reference_feature = values.reshape(1, 4, 10, 15).clone().requires_grad_(True)
        pooled = make_pooler()([reference_feature], [p.proposal_boxes for p in proposals])
        reference_losses = predictor0.losses(predictor0(head0(pooled)), proposals)
        reference_loss = reference_losses["loss_cls"] + reference_losses["loss_box_reg"]
        reference_loss.backward()
        reference_grad = reference_feature.grad

    # the loss itself is not scaled
    assert stage0_loss.item() == pytest.approx(reference_loss.item(), rel=1e-4)
    assert float(reference_grad.abs().max()) > 1e-3
    assert torch.allclose(cascade_grad, reference_grad / num_stages, rtol=1e-4, atol=1e-7)
