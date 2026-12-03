"""CascadeROIHeads.from_config, construction from a config and constructor checks."""

import math

import pytest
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
    StandardROIHeads,
    build_roi_heads,
)
from detectron2.structures import Boxes, ImageList, Instances
from detectron2.utils.events import EventStorage

IMAGE_SIZE = (40, 60)  # height, width


def make_cfg():
    cfg = get_cfg()
    cfg.MODEL.ROI_HEADS.NAME = "CascadeROIHeads"
    cfg.MODEL.ROI_HEADS.IN_FEATURES = ["p2", "p3"]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 16
    cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = 0.5
    cfg.MODEL.ROI_BOX_HEAD.NAME = "FastRCNNConvFCHead"
    cfg.MODEL.ROI_BOX_HEAD.NUM_FC = 1
    cfg.MODEL.ROI_BOX_HEAD.FC_DIM = 8
    cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION = 2
    cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG = True
    return cfg


def make_input_shape(p3_channels=4):
    return {
        "p2": ShapeSpec(channels=4, stride=4),
        "p3": ShapeSpec(channels=p3_channels, stride=8),
    }


def make_features(num_images=1):
    return {
        "p2": torch.ones(num_images, 4, 10, 15),
        "p3": torch.ones(num_images, 4, 5, 8),
    }


def make_proposals(boxes):
    inst = Instances(IMAGE_SIZE)
    inst.proposal_boxes = Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4))
    inst.objectness_logits = torch.zeros(len(inst.proposal_boxes))
    return inst


def make_images(num_images=1):
    return ImageList(torch.zeros(num_images, 3, 40, 60), [IMAGE_SIZE] * num_images)


def zero_parameters(module):
    with torch.no_grad():
        for param in module.parameters():
            param.zero_()
    return module


def sorted_boxes(instances):
    return sorted([round(v, 3) for v in row] for row in instances.pred_boxes.tensor.tolist())


# --------------------------------------------------------------------------- from_config


def test_from_config_returns_the_constructor_arguments():
    ret = CascadeROIHeads.from_config(make_cfg(), make_input_shape())
    assert isinstance(ret, dict)
    assert sorted(ret.keys()) == [
        "batch_size_per_image",
        "box_heads",
        "box_in_features",
        "box_pooler",
        "box_predictors",
        "num_classes",
        "positive_fraction",
        "proposal_append_gt",
        "proposal_matchers",
        "train_on_pred_boxes",
    ]
    # one matcher per stage replaces the single matcher of the other ROI heads
    assert "proposal_matcher" not in ret
    assert ret["batch_size_per_image"] == 16
    assert ret["positive_fraction"] == 0.5
    assert ret["num_classes"] == 3
    assert ret["proposal_append_gt"] is True
    assert ret["train_on_pred_boxes"] is False
    assert list(ret["box_in_features"]) == ["p2", "p3"]
    assert isinstance(ret["box_pooler"], ROIPooler)


def test_from_config_makes_three_stages_by_default():
    ret = CascadeROIHeads.from_config(make_cfg(), make_input_shape())
    for key in ("box_heads", "box_predictors", "proposal_matchers"):
        assert isinstance(ret[key], list)
        assert len(ret[key]) == 3
    assert all(isinstance(h, FastRCNNConvFCHead) for h in ret["box_heads"])
    assert all(isinstance(p, FastRCNNOutputLayers) for p in ret["box_predictors"])
    assert all(isinstance(m, Matcher) for m in ret["proposal_matchers"])


def test_from_config_number_of_stages_follows_the_cascade_settings():
    cfg = make_cfg()
    cfg.MODEL.ROI_BOX_CASCADE_HEAD.IOUS = (0.5, 0.75)
    cfg.MODEL.ROI_BOX_CASCADE_HEAD.BBOX_REG_WEIGHTS = (
        (10.0, 10.0, 5.0, 5.0),
        (40.0, 40.0, 20.0, 20.0),
    )
    ret = CascadeROIHeads.from_config(cfg, make_input_shape())
    assert len(ret["box_heads"]) == 2
    assert len(ret["box_predictors"]) == 2
    assert len(ret["proposal_matchers"]) == 2
    # IoU 0.7 is foreground for the first matcher only
    quality = torch.tensor([[0.7, 0.8]])
    assert ret["proposal_matchers"][0](quality)[1].tolist() == [1, 1]
    assert ret["proposal_matchers"][1](quality)[1].tolist() == [0, 1]
    # a delta of 40 moves a 10 wide box by 40 and by 10
    proposal = make_proposals([[0.0, 0.0, 10.0, 10.0]])
    predictions = (torch.zeros(1, 4), torch.tensor([[40.0, 0.0, 0.0, 0.0]]))
    moved = [p.predict_boxes(predictions, [proposal])[0].tolist() for p in ret["box_predictors"]]
    assert moved[0] == [pytest.approx([40.0, 0.0, 50.0, 10.0], abs=1e-4)]
    assert moved[1] == [pytest.approx([10.0, 0.0, 20.0, 10.0], abs=1e-4)]


def test_from_config_single_stage():
    cfg = make_cfg()
    cfg.MODEL.ROI_BOX_CASCADE_HEAD.IOUS = (0.5,)
    cfg.MODEL.ROI_BOX_CASCADE_HEAD.BBOX_REG_WEIGHTS = ((10.0, 10.0, 5.0, 5.0),)
    ret = CascadeROIHeads.from_config(cfg, make_input_shape())
    assert len(ret["box_heads"]) == 1
    assert len(ret["box_predictors"]) == 1
    assert len(ret["proposal_matchers"]) == 1


def test_from_config_matchers_use_the_cascade_ious():
    ret = CascadeROIHeads.from_config(make_cfg(), make_input_shape())
    # one object, proposals with IoU 0.45, 0.5, 0.55, 0.6, 0.65, 0.7 and 0.75
    quality = torch.tensor([[0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]])
    labels = []
    for matcher in ret["proposal_matchers"]:
        matched_idxs, matched_labels = matcher(quality)
        assert matched_idxs.tolist() == [0] * 7
        labels.append(matched_labels.tolist())
    assert labels == [
        [0, 1, 1, 1, 1, 1, 1],  # IoU 0.5
        [0, 0, 0, 1, 1, 1, 1],  # IoU 0.6
        [0, 0, 0, 0, 0, 1, 1],  # IoU 0.7
    ]


def test_from_config_matchers_do_not_allow_low_quality_matches():
    ret = CascadeROIHeads.from_config(make_cfg(), make_input_shape())
    # the best proposal of the object is below every threshold and stays background
    quality = torch.tensor([[0.3, 0.2]])
    for matcher in ret["proposal_matchers"]:
        assert matcher(quality)[1].tolist() == [0, 0]


def test_from_config_predictors_use_the_cascade_regression_weights():
    ret = CascadeROIHeads.from_config(make_cfg(), make_input_shape())
    proposal = make_proposals([[0.0, 0.0, 10.0, 10.0]])
    # dx = 30 / weight in units of the 10 wide box, dh = 15 * log(2) / weight
    predictions = (torch.zeros(1, 4), torch.tensor([[30.0, 0.0, 0.0, 15.0 * math.log(2.0)]]))
    moved = [p.predict_boxes(predictions, [proposal]) for p in ret["box_predictors"]]
    assert all(len(m) == 1 and m[0].shape == (1, 4) for m in moved)
    # weights (10, 10, 5, 5): dx = 3, height * 8
    assert moved[0][0].tolist() == [pytest.approx([30.0, -35.0, 40.0, 45.0], abs=1e-3)]
    # weights (20, 20, 10, 10): dx = 1.5, height * 2 ** 1.5
    half = 5.0 * 2.0**1.5
    assert moved[1][0].tolist() == [pytest.approx([15.0, 5.0 - half, 25.0, 5.0 + half], abs=1e-3)]
    # weights (30, 30, 15, 15): dx = 1, height * 2
    assert moved[2][0].tolist() == [pytest.approx([10.0, -5.0, 20.0, 15.0], abs=1e-3)]


def test_from_config_heads_and_predictors_fit_the_pooled_features():
    ret = CascadeROIHeads.from_config(make_cfg(), make_input_shape())
    features = make_features()
    boxes = [Boxes(torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 40.0, 40.0]]))]
    pooled = ret["box_pooler"]([features["p2"], features["p3"]], boxes)
    assert pooled.shape == (2, 4, 2, 2)
    for head, predictor in zip(ret["box_heads"], ret["box_predictors"]):
        assert head.output_shape.channels == 8
        box_features = head(pooled)
        assert box_features.shape == (2, 8)
        scores, deltas = predictor(box_features)
        # three classes and background; one class-agnostic box
        assert scores.shape == (2, 4)
        assert deltas.shape == (2, 4)


def test_from_config_stages_do_not_share_parameters():
    ret = CascadeROIHeads.from_config(make_cfg(), make_input_shape())
    for modules in (ret["box_heads"], ret["box_predictors"]):
        with torch.no_grad():
            for param in modules[0].parameters():
                param.fill_(7.0)
        for other in modules[1:]:
            values = torch.cat([p.detach().flatten() for p in other.parameters()])
            assert values.numel() > 0
            assert not bool((values == 7.0).any())


def test_from_config_with_mask_head():
    cfg = make_cfg()
    cfg.MODEL.MASK_ON = True
    cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 2
    cfg.MODEL.ROI_MASK_HEAD.CONV_DIM = 4
    ret = CascadeROIHeads.from_config(cfg, make_input_shape())
    assert sorted(ret.keys()) == [
        "batch_size_per_image",
        "box_heads",
        "box_in_features",
        "box_pooler",
        "box_predictors",
        "mask_head",
        "mask_in_features",
        "mask_pooler",
        "num_classes",
        "positive_fraction",
        "proposal_append_gt",
        "proposal_matchers",
        "train_on_pred_boxes",
    ]
    assert list(ret["mask_in_features"]) == ["p2", "p3"]
    assert len(ret["box_heads"]) == 3

    heads = zero_parameters(CascadeROIHeads(**ret)).eval()
    with torch.no_grad():
        pred_instances, losses = heads(
            make_images(), make_features(), [make_proposals([[0.0, 0.0, 10.0, 10.0]])]
        )
    assert losses == {}
    inst = pred_instances[0]
    assert sorted(inst.get_fields().keys()) == [
        "pred_boxes",
        "pred_classes",
        "pred_masks",
        "scores",
    ]
    assert len(inst) == 3
    # one mask per detection, twice the pooled 2 x 2 size; all logits zero
    assert inst.pred_masks.shape == (3, 1, 4, 4)
    assert inst.pred_masks.flatten().tolist() == pytest.approx([0.5] * 48)


def test_from_config_requires_class_agnostic_regression():
    cfg = make_cfg()
    cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG = False
    with pytest.raises(AssertionError) as info:
        CascadeROIHeads.from_config(cfg, make_input_shape())
    assert str(info.value) == "CascadeROIHeads only support class-agnostic regression now!"
    with pytest.raises(AssertionError) as info:
        build_roi_heads(cfg, make_input_shape())
    assert str(info.value) == "CascadeROIHeads only support class-agnostic regression now!"


def test_from_config_requires_as_many_weights_as_ious():
    cfg = make_cfg()
    cfg.MODEL.ROI_BOX_CASCADE_HEAD.IOUS = (0.5, 0.6)
    with pytest.raises(AssertionError):
        CascadeROIHeads.from_config(cfg, make_input_shape())


def test_from_config_requires_first_iou_to_be_the_roi_heads_threshold():
    cfg = make_cfg()
    cfg.MODEL.ROI_BOX_CASCADE_HEAD.IOUS = (0.4, 0.6, 0.7)
    with pytest.raises(AssertionError):
        CascadeROIHeads.from_config(cfg, make_input_shape())
    # the same IoUs are accepted once the ROI heads' threshold agrees
    cfg.MODEL.ROI_HEADS.IOU_THRESHOLDS = [0.4]
    ret = CascadeROIHeads.from_config(cfg, make_input_shape())
    quality = torch.tensor([[0.45, 0.65]])
    assert [m(quality)[1].tolist() for m in ret["proposal_matchers"]] == [[1, 1], [0, 1], [0, 0]]


def test_from_config_requires_equal_channels_of_the_input_features():
    with pytest.raises(AssertionError) as info:
        CascadeROIHeads.from_config(make_cfg(), make_input_shape(p3_channels=8))
    assert str(info.value) == "[4, 8]"


# ------------------------------------------------------------- building from a config


def test_built_from_config_through_the_class_and_the_registry():
    cfg = make_cfg()
    for heads in (
        CascadeROIHeads(cfg, make_input_shape()),
        CascadeROIHeads(cfg=cfg, input_shape=make_input_shape()),
        build_roi_heads(cfg, make_input_shape()),
    ):
        assert isinstance(heads, CascadeROIHeads)
        assert isinstance(heads, StandardROIHeads)
        assert heads.training


def test_inference_of_heads_built_from_config():
    cfg = make_cfg()
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.2
    # with all parameters zero every stage keeps the boxes and scores every class 1/4
    heads = zero_parameters(build_roi_heads(cfg, make_input_shape())).eval()
    boxes = [[0.0, 0.0, 10.0, 10.0], [30.0, 20.0, 50.0, 40.0]]
    with torch.no_grad():
        pred_instances, losses = heads(make_images(), make_features(), [make_proposals(boxes)])
    assert losses == {}
    inst = pred_instances[0]
    assert sorted(inst.get_fields().keys()) == ["pred_boxes", "pred_classes", "scores"]
    assert len(inst) == 6
    assert sorted_boxes(inst) == [boxes[0]] * 3 + [boxes[1]] * 3
    assert sorted(inst.pred_classes.tolist()) == [0, 0, 1, 1, 2, 2]
    assert inst.scores.tolist() == pytest.approx([0.25] * 6, abs=1e-6)


def test_test_time_settings_of_the_config_apply_to_the_cascade():
    boxes = [[0.0, 0.0, 10.0, 10.0], [30.0, 20.0, 50.0, 40.0]]

    cfg = make_cfg()
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3  # above the 1/4 of every class
    heads = zero_parameters(build_roi_heads(cfg, make_input_shape())).eval()
    with torch.no_grad():
        inst = heads(make_images(), make_features(), [make_proposals(boxes)])[0][0]
    assert len(inst) == 0

    cfg = make_cfg()
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.2
    cfg.TEST.DETECTIONS_PER_IMAGE = 4
    heads = zero_parameters(build_roi_heads(cfg, make_input_shape())).eval()
    with torch.no_grad():
        inst = heads(make_images(), make_features(), [make_proposals(boxes)])[0][0]
    assert len(inst) == 4
    assert inst.scores.tolist() == pytest.approx([0.25] * 4, abs=1e-6)


def test_training_of_heads_built_from_config():
    heads = zero_parameters(build_roi_heads(make_cfg(), make_input_shape()))
    target = Instances(IMAGE_SIZE)
    target.gt_boxes = Boxes(torch.tensor([[0.0, 0.0, 20.0, 20.0]]))
    target.gt_classes = torch.tensor([1])
    # IoU 0.65 with the object: foreground for the stages at 0.5 and 0.6 only
    with EventStorage() as storage:
        proposals, losses = heads(
            make_images(), make_features(), [make_proposals([[0.0, 0.0, 13.0, 20.0]])], [target]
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
    # the object itself is appended to the proposals (the config's default)
    assert len(proposals) == 1 and len(proposals[0]) == 2
    assert proposals[0].gt_classes.tolist() == [1, 1]
    assert latest["roi_head/num_fg_samples"] == pytest.approx(2.0)
    assert latest["stage1/roi_head/num_fg_samples"] == pytest.approx(2.0)
    assert latest["stage1/roi_head/num_bg_samples"] == pytest.approx(0.0)
    assert latest["stage2/roi_head/num_fg_samples"] == pytest.approx(1.0)
    assert latest["stage2/roi_head/num_bg_samples"] == pytest.approx(1.0)
    for stage in range(3):
        # all logits zero: uniform over three classes and background
        assert losses["loss_cls_stage{}".format(stage)].item() == pytest.approx(
            math.log(4.0), abs=1e-5
        )
    # predicted deltas are zero; the target of [0,0,13,20] towards [0,0,20,20] is
    # (dx, dw) = (3.5 / 13, log(20 / 13)) times the stage's weights, over 2 proposals
    dx, dw = 3.5 / 13, math.log(20.0 / 13)
    assert losses["loss_box_reg_stage0"].item() == pytest.approx((10 * dx + 5 * dw) / 2, abs=1e-4)
    assert losses["loss_box_reg_stage1"].item() == pytest.approx((20 * dx + 10 * dw) / 2, abs=1e-4)
    assert losses["loss_box_reg_stage2"].item() == 0.0


# ------------------------------------------------------------------ constructor checks


def stage_parts(num_stages):
    box_heads = [
        FastRCNNConvFCHead(ShapeSpec(channels=4, height=2, width=2), conv_dims=[], fc_dims=[4])
        for _ in range(num_stages)
    ]
    box_predictors = [
        FastRCNNOutputLayers(
            ShapeSpec(channels=4),
            box2box_transform=Box2BoxTransform(weights=(10.0, 10.0, 5.0, 5.0)),
            num_classes=2,
            cls_agnostic_bbox_reg=True,
        )
        for _ in range(num_stages)
    ]
    matchers = [Matcher([0.5], [0, 1]) for _ in range(num_stages)]
    return box_heads, box_predictors, matchers


def construct(box_heads, box_predictors, matchers, **kwargs):
    return CascadeROIHeads(
        box_in_features=["p2"],
        box_pooler=ROIPooler(
            output_size=2, scales=(0.25,), sampling_ratio=0, pooler_type="ROIAlignV2"
        ),
        box_heads=box_heads,
        box_predictors=box_predictors,
        proposal_matchers=matchers,
        num_classes=2,
        batch_size_per_image=16,
        positive_fraction=0.5,
        **kwargs,
    )


def test_constructor_accepts_one_part_of_each_kind_per_stage():
    for num_stages in (1, 2, 3):
        box_heads, box_predictors, matchers = stage_parts(num_stages)
        given = sum(p.numel() for m in box_heads + box_predictors for p in m.parameters())
        assert given > 0
        heads = construct(box_heads, box_predictors, matchers)
        assert isinstance(heads, CascadeROIHeads)
        # the parameters of every stage's box head and predictor are the module's own
        assert sum(p.numel() for p in heads.parameters()) == given
        assert len(list(heads.parameters())) == len(
            [p for m in box_heads + box_predictors for p in m.parameters()]
        )


def test_constructor_refuses_a_single_proposal_matcher():
    box_heads, box_predictors, matchers = stage_parts(2)
    with pytest.raises(AssertionError) as info:
        construct(box_heads, box_predictors, matchers, proposal_matcher=Matcher([0.5], [0, 1]))
    assert str(info.value) == (
        "CascadeROIHeads takes 'proposal_matchers=' for each stage instead "
        "of one 'proposal_matcher='."
    )


def test_constructor_requires_one_predictor_per_box_head():
    box_heads, box_predictors, matchers = stage_parts(2)
    with pytest.raises(AssertionError) as info:
        construct(box_heads, box_predictors[:1], matchers)
    assert str(info.value) == "1 != 2!"
    with pytest.raises(AssertionError) as info:
        construct(box_heads, stage_parts(3)[1], matchers)
    assert str(info.value) == "3 != 2!"


def test_constructor_requires_one_matcher_per_box_head():
    box_heads, box_predictors, matchers = stage_parts(2)
    with pytest.raises(AssertionError) as info:
        construct(box_heads, box_predictors, matchers[:1])
    assert str(info.value) == "1 != 2!"
    with pytest.raises(AssertionError) as info:
        construct(box_heads, box_predictors, matchers + [Matcher([0.7], [0, 1])])
    assert str(info.value) == "3 != 2!"


def test_constructor_requires_the_stage_arguments():
    box_heads, box_predictors, matchers = stage_parts(2)
    with pytest.raises(TypeError):
        CascadeROIHeads(
            box_in_features=["p2"],
            box_pooler=ROIPooler(
                output_size=2, scales=(0.25,), sampling_ratio=0, pooler_type="ROIAlignV2"
            ),
            box_heads=box_heads,
            box_predictors=box_predictors,
            num_classes=2,
            batch_size_per_image=16,
            positive_fraction=0.5,
        )
