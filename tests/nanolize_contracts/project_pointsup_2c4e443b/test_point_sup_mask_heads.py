"""Point-supervised mask heads of projects/PointSup, through point_sup.mask_head."""
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F


def find_project_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    for start in (here, os.getcwd()):
        cur = start
        while True:
            cand = os.path.join(cur, "projects", "PointSup")
            if os.path.isdir(cand):
                return cand
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    raise RuntimeError("projects/PointSup not found")


PROJECT_DIR = find_project_dir()
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from detectron2.config import CfgNode, get_cfg  # noqa: E402
from detectron2.layers import ShapeSpec  # noqa: E402
from detectron2.modeling import ROI_MASK_HEAD_REGISTRY, build_mask_head  # noqa: E402
from detectron2.modeling.roi_heads import MaskRCNNConvUpsampleHead  # noqa: E402
from detectron2.structures import Boxes, Instances  # noqa: E402
from detectron2.utils.events import EventStorage  # noqa: E402
from point_sup.mask_head import (  # noqa: E402
    ImplicitPointRendPointSupHead,
    MaskRCNNConvUpsamplePointSupHead,
)

LN2 = math.log(2.0)


def make_conv_head(num_classes=2, seed=0):
    torch.manual_seed(seed)
    return MaskRCNNConvUpsamplePointSupHead(
        ShapeSpec(channels=3, height=4, width=4), num_classes=num_classes, conv_dims=[4, 4]
    )


def constant_logit_state(head, biases):
    """All weights zero, so that every logit of class c equals biases[c]."""
    state = {k: torch.zeros_like(v) for k, v in head.state_dict().items()}
    state["predictor.bias"] = torch.tensor(biases, dtype=torch.float32)
    return state


def roi_features(n=2):
    return (torch.arange(n * 3 * 4 * 4, dtype=torch.float32).reshape(n, 3, 4, 4) % 11) / 11.0


def train_instances(coords, labels, boxes=None, classes=None):
    inst = Instances((40, 40))
    inst.proposal_boxes = Boxes(
        torch.tensor(boxes or [[0.0, 0.0, 10.0, 10.0], [10.0, 20.0, 30.0, 40.0]])
    )
    inst.gt_classes = torch.tensor(classes if classes is not None else [0, 1])
    inst.gt_point_coords = torch.tensor(coords, dtype=torch.float64)
    inst.gt_point_labels = torch.tensor(labels, dtype=torch.float64)
    return inst


def bce(logit, label):
    return math.log1p(math.exp(logit)) - label * logit


def test_conv_head_is_a_registered_mask_rcnn_conv_upsample_head():
    assert issubclass(MaskRCNNConvUpsamplePointSupHead, MaskRCNNConvUpsampleHead)
    assert ROI_MASK_HEAD_REGISTRY.get("MaskRCNNConvUpsamplePointSupHead") == (
        MaskRCNNConvUpsamplePointSupHead
    )
    assert ROI_MASK_HEAD_REGISTRY.get("ImplicitPointRendPointSupHead") == (
        ImplicitPointRendPointSupHead
    )
    cfg = get_cfg()
    cfg.merge_from_list(
        [
            "MODEL.ROI_MASK_HEAD.NAME", "MaskRCNNConvUpsamplePointSupHead",
            "MODEL.ROI_MASK_HEAD.NUM_CONV", 1,
            "MODEL.ROI_MASK_HEAD.CONV_DIM", 4,
            "MODEL.ROI_HEADS.NUM_CLASSES", 2,
        ]
    )
    head = build_mask_head(cfg, ShapeSpec(channels=3, height=4, width=4))
    assert isinstance(head, MaskRCNNConvUpsamplePointSupHead)
    head.eval()
    inst = Instances((40, 40))
    inst.pred_classes = torch.tensor([1])
    out = head(roi_features(1), [inst])
    assert tuple(out[0].pred_masks.shape) == (1, 1, 8, 8)


def test_training_loss_with_near_zero_initial_logits_is_ln2_per_inside_point():
    head = make_conv_head()
    head.load_state_dict(constant_logit_state(head, [0.0, 0.0]))
    # 4 of the 6 points lie inside their proposal box; the mean runs over all 6.
    inst = train_instances(
        [[[2.5, 2.5], [7.5, 5.0], [12.0, 3.0]], [[15.0, 25.0], [20.0, 30.0], [5.0, 5.0]]],
        [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
    )
    with EventStorage():
        losses = head(roi_features(), [inst])
    assert sorted(losses) == ["loss_mask"]
    assert losses["loss_mask"].dim() == 0
    assert losses["loss_mask"].item() == pytest.approx(LN2 * 4 / 6, abs=1e-6)


def test_training_loss_uses_logit_of_gt_class_and_ignores_points_outside_box():
    head = make_conv_head()
    head.load_state_dict(constant_logit_state(head, [1.5, -0.75]))
    inst = train_instances(
        # box-normalized coordinates of the inside points stay within the interior of the
        # 8x8 logit grid, so bilinear sampling returns the constant logit exactly
        [[[2.5, 2.5], [7.5, 5.0], [12.0, 3.0]], [[15.0, 25.0], [20.0, 30.0], [5.0, 5.0]]],
        [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
    )
    with EventStorage():
        loss = head(roi_features(), [inst])["loss_mask"]
    expected = (bce(1.5, 1.0) + bce(1.5, 0.0) + bce(-0.75, 0.0) + bce(-0.75, 1.0)) / 6
    assert loss.item() == pytest.approx(expected, abs=1e-5)

    swapped = train_instances(
        [[[2.5, 2.5], [7.5, 5.0], [12.0, 3.0]], [[15.0, 25.0], [20.0, 30.0], [5.0, 5.0]]],
        [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
        classes=[1, 0],
    )
    with EventStorage():
        loss = head(roi_features(), [swapped])["loss_mask"]
    expected = (bce(-0.75, 1.0) + bce(-0.75, 0.0) + bce(1.5, 0.0) + bce(1.5, 1.0)) / 6
    assert loss.item() == pytest.approx(expected, abs=1e-5)


def test_training_loss_matches_bilinear_sampling_of_layers_output():
    head = make_conv_head(seed=3)
    state = {
        k: torch.linspace(-0.4, 0.5, v.numel()).reshape(v.shape)
        for k, v in head.state_dict().items()
    }
    head.load_state_dict(state)
    x = roi_features()
    boxes = [[0.0, 0.0, 10.0, 10.0], [10.0, 20.0, 30.0, 40.0]]
    coords = [
        [[0.0, 0.0], [9.9, 0.3], [4.0, 6.5], [10.5, 5.0]],
        [[10.0, 40.0], [29.0, 21.0], [18.0, 33.0], [20.0, 19.0]],
    ]
    labels = [[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, -1.0, 0.0]]
    inst = train_instances(coords, labels, boxes=boxes, classes=[1, 0])
    with EventStorage():
        loss = head(x, [inst])["loss_mask"]

    logits = head.layers(x)
    assert tuple(logits.shape) == (2, 2, 8, 8)
    b = torch.tensor(boxes)
    c = torch.tensor(coords)
    norm = (c - b[:, None, :2]) / (b[:, None, 2:] - b[:, None, :2])
    sampled = F.grid_sample(logits, (2.0 * norm - 1.0).unsqueeze(2), align_corners=False)
    sampled = sampled.squeeze(3)[torch.arange(2), torch.tensor([1, 0])]
    lab = torch.tensor(labels)
    outside = ((norm < 0) | (norm > 1)).any(dim=2)
    valid = (lab != -1) & ~outside
    assert valid.tolist() == [[True, True, True, False], [True, True, False, False]]
    per_point = F.binary_cross_entropy_with_logits(
        sampled, lab.clamp(min=0), reduction="none"
    )
    expected = (per_point * valid).sum() / 8
    assert expected.item() > 0.1
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    assert loss.requires_grad


def test_training_does_not_change_the_instances_point_labels():
    head = make_conv_head()
    labels = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
    coords = [[[2.5, 2.5], [7.5, 5.0], [12.0, 3.0]], [[15.0, 25.0], [20.0, 30.0], [5.0, 5.0]]]
    inst = train_instances(coords, labels)
    with EventStorage():
        head(roi_features(), [inst])
    assert inst.gt_point_labels.tolist() == labels
    assert inst.gt_point_coords.tolist() == coords


def test_training_with_every_point_outside_or_ignored_gives_zero_loss():
    head = make_conv_head()
    head.load_state_dict(constant_logit_state(head, [2.0, -3.0]))
    outside = train_instances(
        [[[12.0, 3.0], [-1.0, 5.0]], [[5.0, 5.0], [20.0, 41.0]]],
        [[1.0, 0.0], [1.0, 0.0]],
    )
    ignored = train_instances(
        [[[2.5, 2.5], [7.5, 5.0]], [[15.0, 25.0], [20.0, 30.0]]],
        [[-1.0, -1.0], [-1.0, -1.0]],
    )
    with EventStorage():
        assert head(roi_features(), [outside])["loss_mask"].item() == 0.0
        assert head(roi_features(), [ignored])["loss_mask"].item() == 0.0
        # a single labelled inside point makes the loss positive again
        one = train_instances(
            [[[2.5, 2.5], [7.5, 5.0]], [[15.0, 25.0], [20.0, 30.0]]],
            [[-1.0, -1.0], [-1.0, 1.0]],
        )
        assert head(roi_features(), [one])["loss_mask"].item() == pytest.approx(
            bce(-3.0, 1.0) / 4, abs=1e-5
        )


def test_training_points_on_the_box_border_count_as_inside():
    head = make_conv_head()
    head.load_state_dict(constant_logit_state(head, [0.0, 0.0]))
    with EventStorage():
        on_border = train_instances(
            [[[0.0, 5.0], [10.0, 5.0]]], [[1.0, 1.0]], boxes=[[0.0, 0.0, 10.0, 10.0]], classes=[0]
        )
        # zero logits everywhere: each counted point contributes ln 2
        assert head(roi_features(1), [on_border])["loss_mask"].item() == pytest.approx(
            LN2, abs=1e-6
        )
        just_out = train_instances(
            [[[-0.01, 5.0], [10.01, 5.0]]],
            [[1.0, 1.0]],
            boxes=[[0.0, 0.0, 10.0, 10.0]],
            classes=[0],
        )
        assert head(roi_features(1), [just_out])["loss_mask"].item() == 0.0


def test_training_with_no_proposals_returns_zero_loss():
    head = make_conv_head()
    empty = Instances((40, 40))
    empty.proposal_boxes = Boxes(torch.zeros(0, 4))
    empty.gt_classes = torch.zeros(0, dtype=torch.int64)
    with EventStorage():
        losses = head(torch.zeros(0, 3, 4, 4), [empty])
    assert sorted(losses) == ["loss_mask"]
    assert losses["loss_mask"].item() == 0.0


def test_training_skips_images_without_proposals_in_a_batch():
    head = make_conv_head()
    head.load_state_dict(constant_logit_state(head, [0.0, 0.0]))
    empty = Instances((40, 40))
    empty.proposal_boxes = Boxes(torch.zeros(0, 4))
    empty.gt_classes = torch.zeros(0, dtype=torch.int64)
    first = train_instances(
        [[[2.5, 2.5], [7.5, 5.0]]], [[1.0, 0.0]], boxes=[[0.0, 0.0, 10.0, 10.0]], classes=[0]
    )
    second = train_instances(
        [[[15.0, 25.0], [5.0, 5.0]]], [[1.0, 0.0]], boxes=[[10.0, 20.0, 30.0, 40.0]], classes=[1]
    )
    with EventStorage():
        loss = head(roi_features(), [first, empty, second])["loss_mask"]
    assert loss.item() == pytest.approx(LN2 * 3 / 4, abs=1e-6)


def test_training_rejects_feature_count_that_differs_from_proposal_count():
    head = make_conv_head()
    inst = train_instances(
        [[[2.5, 2.5]], [[15.0, 25.0]]],
        [[1.0], [0.0]],
    )
    with EventStorage():
        with pytest.raises(AssertionError):
            head(roi_features(3), [inst])


def test_inference_attaches_sigmoid_masks_of_predicted_classes():
    head = make_conv_head(seed=5)
    state = {
        k: torch.linspace(-0.4, 0.5, v.numel()).reshape(v.shape)
        for k, v in head.state_dict().items()
    }
    head.load_state_dict(state)
    head.eval()
    x = roi_features(3)
    first = Instances((40, 40))
    first.pred_classes = torch.tensor([1, 0])
    second = Instances((40, 40))
    second.pred_classes = torch.tensor([1])
    with torch.no_grad():
        out = head(x, [first, second])
        probs = head.layers(x).sigmoid()
    assert len(out) == 2
    assert tuple(out[0].pred_masks.shape) == (2, 1, 8, 8)
    assert tuple(out[1].pred_masks.shape) == (1, 1, 8, 8)
    assert torch.allclose(out[0].pred_masks[0, 0], probs[0, 1], atol=1e-6)
    assert torch.allclose(out[0].pred_masks[1, 0], probs[1, 0], atol=1e-6)
    assert torch.allclose(out[1].pred_masks[0, 0], probs[2, 1], atol=1e-6)
    assert not torch.allclose(probs[0, 1], probs[0, 0], atol=1e-3)
    assert first.has("pred_masks") and second.has("pred_masks")
    assert out[0].pred_classes.tolist() == [1, 0]


def test_inference_with_class_agnostic_head_and_no_detections():
    head = make_conv_head(num_classes=1)
    head.load_state_dict(constant_logit_state(head, [math.log(3.0)]))
    head.eval()
    inst = Instances((40, 40))
    inst.pred_classes = torch.tensor([0, 0])
    with torch.no_grad():
        out = head(roi_features(2), [inst])
    assert tuple(out[0].pred_masks.shape) == (2, 1, 8, 8)
    assert torch.allclose(out[0].pred_masks, torch.full((2, 1, 8, 8), 0.75), atol=1e-6)

    none = Instances((40, 40))
    none.pred_classes = torch.zeros(0, dtype=torch.int64)
    with torch.no_grad():
        out = head(torch.zeros(0, 3, 4, 4), [none])
    assert len(out) == 1
    assert tuple(out[0].pred_masks.shape) == (0, 1, 8, 8)


def implicit_cfg():
    cfg = get_cfg()
    cfg.MODEL.set_new_allowed(True)
    cfg.MODEL.ROI_MASK_HEAD.set_new_allowed(True)
    extra = {
        "MODEL": {
            "ROI_HEADS": {"NUM_CLASSES": 2},
            "ROI_MASK_HEAD": {
                "NAME": "ImplicitPointRendPointSupHead",
                "IN_FEATURES": ("p2",),
                "FC_DIM": 8,
                "NUM_FC": 1,
                "OUTPUT_SIDE_RESOLUTION": 4,
                "POOLER_RESOLUTION": 4,
                "CONV_DIM": 4,
                "POINT_HEAD_ON": True,
            },
            "POINT_HEAD": {
                "NAME": "ImplicitPointHead",
                "NUM_CLASSES": 2,
                "IN_FEATURES": ("p2",),
                "TRAIN_NUM_POINTS": 3,
                "SUBDIVISION_STEPS": 1,
                "SUBDIVISION_NUM_POINTS": 16,
                "FC_DIM": 4,
                "NUM_FC": 1,
                "CLS_AGNOSTIC_MASK": False,
            },
            "IMPLICIT_POINTREND": {
                "IMAGE_FEATURE_ENABLED": True,
                "POS_ENC_ENABLED": False,
                "PARAMS_L2_REGULARIZER": 0.5,
            },
        }
    }
    cfg.merge_from_other_cfg(CfgNode(extra))
    return cfg


def make_implicit_head():
    torch.manual_seed(0)
    head = build_mask_head(implicit_cfg(), {"p2": ShapeSpec(channels=4, stride=4)})
    state = {
        k: torch.linspace(-0.05, 0.06, v.numel()).reshape(v.shape)
        for k, v in head.state_dict().items()
    }
    head.load_state_dict(state)
    return head


def implicit_features():
    return {"p2": (torch.arange(4 * 10 * 10, dtype=torch.float32).reshape(1, 4, 10, 10) % 7) / 7}


# loss observed on the original for the fixed weights, features and points below
IMPLICIT_LOSS = 0.4627726972103119
IMPLICIT_COORDS = [[[2.5, 2.5], [7.5, 5.0], [12.0, 3.0]], [[15.0, 25.0], [20.0, 30.0], [5.0, 5.0]]]


def test_implicit_head_trains_from_point_annotations_without_gt_masks():
    head = make_implicit_head()
    assert isinstance(head, ImplicitPointRendPointSupHead)
    feats = implicit_features()
    labels = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
    values = []
    for seed in (0, 1):
        # the training points are the annotated ones, not random samples
        torch.manual_seed(seed)
        with EventStorage():
            losses = head(feats, [train_instances(IMPLICIT_COORDS, labels)])
        assert sorted(losses) == ["loss_l2", "loss_mask_point"]
        values.append(losses["loss_mask_point"].item())
    assert values[0] == values[1]
    assert values[0] == pytest.approx(IMPLICIT_LOSS, rel=1e-4)


def test_implicit_head_loss_follows_labels_of_inside_points_only():
    head = make_implicit_head()
    feats = implicit_features()

    def loss(coords, labels):
        with EventStorage():
            return head(feats, [train_instances(coords, labels)])["loss_mask_point"].item()

    base = loss(IMPLICIT_COORDS, [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    # third point of each instance lies outside its proposal box: label and place are ignored
    assert loss(IMPLICIT_COORDS, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]) == pytest.approx(
        base, rel=1e-6
    )
    moved_outside = [
        [[2.5, 2.5], [7.5, 5.0], [32.0, 3.0]],
        [[15.0, 25.0], [20.0, 30.0], [35.0, 5.0]],
    ]
    assert loss(moved_outside, [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]) == pytest.approx(
        base, rel=1e-6
    )
    # an inside point matters
    flipped = loss(IMPLICIT_COORDS, [[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    assert abs(flipped - base) > 1e-3
    # nothing labelled inside any box: no point loss at all
    assert loss(IMPLICIT_COORDS, [[-1.0, -1.0, 1.0], [-1.0, -1.0, 0.0]]) == 0.0

