"""Behavior of the TensorMask meta architecture through its public methods, on the CPU.

The model is built the way a user builds it: from a config node, with a backbone that the
config selects by its registered name. That backbone gives all-zero features, so that the
outputs of ``forward`` do not depend on the randomly initialised weights of the head.
"""
import math
import pathlib
import sys

import pytest
import torch

for base in (pathlib.Path(__file__).resolve().parents[3], pathlib.Path.cwd()):
    project_dir = base / "projects" / "TensorMask"
    if project_dir.is_dir() and str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))

from detectron2.config import CfgNode, get_cfg  # noqa: E402
from detectron2.layers import ShapeSpec  # noqa: E402
from detectron2.modeling import BACKBONE_REGISTRY, Backbone, build_model  # noqa: E402
from detectron2.structures import BitMasks, Boxes, ImageList, Instances  # noqa: E402

from tensormask.arch import TensorMask  # noqa: E402

NUM_CLASSES = 3


@BACKBONE_REGISTRY.register()
class NanolizeTensorMaskZeroBackbone(Backbone):
    """Two feature levels (strides 4 and 8) that are zero everywhere."""

    def __init__(self, cfg, input_shape):
        super().__init__()

    def forward(self, x):
        n, h, w = x.shape[0], x.shape[2], x.shape[3]
        return {
            "p2": x.new_zeros((n, 4, h // 4, w // 4)),
            "p3": x.new_zeros((n, 4, h // 8, w // 8)),
        }

    def output_shape(self):
        return {"p2": ShapeSpec(channels=4, stride=4), "p3": ShapeSpec(channels=4, stride=8)}

    @property
    def size_divisibility(self):
        return 8


def make_cfg(*extra):
    cfg = get_cfg()
    cfg.MODEL.set_new_allowed(True)
    cfg.merge_from_other_cfg(
        CfgNode(
            {
                "MODEL": {
                    "TENSOR_MASK": {
                        "IN_FEATURES": ["p2", "p3"],
                        "NUM_CONVS": 1,
                        "NUM_CLASSES": NUM_CLASSES,
                        "CLS_CHANNELS": 8,
                        "SCORE_THRESH_TEST": 0.05,
                        "TOPK_CANDIDATES_TEST": 6000,
                        "NMS_THRESH_TEST": 0.5,
                        "BBOX_CHANNELS": 8,
                        "BBOX_REG_WEIGHTS": (1.5, 1.5, 0.75, 0.75),
                        "FOCAL_LOSS_GAMMA": 3.0,
                        "FOCAL_LOSS_ALPHA": 0.3,
                        "MASK_CHANNELS": 8,
                        "MASK_LOSS_WEIGHT": 2.0,
                        "POSITIVE_WEIGHT": 1.5,
                        "ALIGNED_ON": False,
                        "BIPYRAMID_ON": False,
                    }
                }
            }
        )
    )
    cfg.merge_from_list(
        [
            "MODEL.META_ARCHITECTURE", "TensorMask",
            "MODEL.MASK_ON", True,
            "MODEL.DEVICE", "cpu",
            "MODEL.BACKBONE.NAME", "NanolizeTensorMaskZeroBackbone",
            "MODEL.ANCHOR_GENERATOR.SIZES", [[44, 60], [88, 120]],
            "MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS", [[1.0]],
            "MODEL.PIXEL_MEAN", [10.0, 20.0, 30.0],
            "MODEL.PIXEL_STD", [2.0, 4.0, 5.0],
        ]
        + list(extra)
    )
    return cfg


def make_model(*extra):
    return TensorMask(make_cfg(*extra))


def one_image_anchors():
    """Hand-made anchors of one image: four on level 0 (unit 4), two on level 1 (unit 8)."""
    level0 = Boxes(
        torch.tensor(
            [[10.0, 10, 54, 54], [2, 2, 62, 62], [14, 10, 58, 54], [18, 10, 62, 54]]
        )
    )
    level1 = Boxes(torch.tensor([[-12.0, -12, 76, 76], [0, 0, 88, 88]]))
    units = [torch.full((4,), 4.0), torch.full((2,), 8.0)]
    # (level, image, h, w, anchor)
    indexes = [
        torch.tensor([[0, 0, 8, 8, 0], [0, 0, 8, 8, 1], [0, 0, 8, 9, 0], [0, 0, 8, 10, 0]]),
        torch.tensor([[1, 0, 4, 4, 0], [1, 0, 5, 5, 0]]),
    ]
    return [level0, level1], units, indexes


def make_target(boxes, classes, size=(64, 64), left=30):
    """Ground truth whose masks cover the columns ``[0, left)`` of the image."""
    masks = torch.zeros((len(classes),) + size, dtype=torch.bool)
    masks[:, :, :left] = True
    inst = Instances(
        size,
        gt_boxes=Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)),
        gt_classes=torch.tensor(classes, dtype=torch.int64),
        gt_masks=BitMasks(masks),
    )
    return inst


BOX_SMALL = [20.0, 20, 44, 44]  # centre (32, 32), side 24
BOX_LARGE = [6.0, 6, 58, 58]  # centre (32, 32), side 52


def nested_tolist(nested):
    return [[None if t is None else t.tolist() for t in level] for level in nested]


def nested_shapes(nested):
    return [[None if t is None else tuple(t.shape) for t in level] for level in nested]


# --------------------------------------------------------------------------- construction


def test_model_is_a_module_and_reports_cpu_device():
    model = make_model()
    assert isinstance(model, torch.nn.Module)
    assert model.device == torch.device("cpu")
    assert model.to(torch.device("cpu")).device == torch.device("cpu")
    assert model.training is True


def test_meta_architecture_name_builds_tensormask():
    model = build_model(make_cfg())
    assert isinstance(model, TensorMask)
    assert model.device == torch.device("cpu")


# --------------------------------------------------------------------------- preprocess_image


def test_preprocess_image_normalizes_pads_and_batches():
    model = make_model()
    images = model.preprocess_image(
        [{"image": torch.full((3, 5, 7), 30.0)}, {"image": torch.full((3, 12, 9), 50.0)}]
    )
    assert isinstance(images, ImageList)
    assert [tuple(s) for s in images.image_sizes] == [(5, 7), (12, 9)]
    # padded to the next multiple of the backbone's size divisibility (8)
    assert tuple(images.tensor.shape) == (2, 3, 16, 16)
    first = torch.zeros(3, 16, 16)
    first[:, :5, :7] = torch.tensor([10.0, 2.5, 0.0]).view(3, 1, 1)
    second = torch.zeros(3, 16, 16)
    second[:, :12, :9] = torch.tensor([20.0, 7.5, 4.0]).view(3, 1, 1)
    assert torch.allclose(images.tensor[0], first)
    assert torch.allclose(images.tensor[1], second)


def test_preprocess_image_uint8_input_and_exact_multiple_size():
    model = make_model()
    images = model.preprocess_image([{"image": torch.full((3, 8, 16), 12, dtype=torch.uint8)}])
    assert tuple(images.tensor.shape) == (1, 3, 8, 16)
    assert images.tensor.dtype == torch.float32
    assert [tuple(s) for s in images.image_sizes] == [(8, 16)]
    expected = torch.tensor([1.0, -2.0, -3.6]).view(1, 3, 1, 1).expand(1, 3, 8, 16)
    assert torch.allclose(images.tensor, expected)


# --------------------------------------------------------------------------- get_ground_truth


def test_get_ground_truth_assigns_anchors_by_containment_scale_and_centre():
    model = make_model()
    anchors, units, indexes = one_image_anchors()
    target = make_target([BOX_SMALL, BOX_LARGE], [2, 0])
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [target]
    )
    classes_target, valid = class_info
    deltas, fg = delta_info
    gt_masks, gt_mask_inds = mask_info

    # anchor 0 and 2 (side 44, centre at most one unit away) -> small box, class 2
    # anchor 1 (side 60) and anchor 4 (side 88, level 1) -> large box, class 0
    # anchor 3 (centre two units away) and anchor 5 (centre 1.5 units away) -> background
    assert num_fg == 4
    assert classes_target.dtype == torch.float32
    assert classes_target.tolist() == [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
    assert valid.tolist() == [True] * 6
    assert fg.tolist() == [True, True, True, False, True, False]

    w = 0.75
    expected = torch.tensor(
        [
            [0.0, 0.0, w * math.log(24 / 44), w * math.log(24 / 44)],
            [0.0, 0.0, w * math.log(52 / 60), w * math.log(52 / 60)],
            [1.5 * (32 - 36) / 44, 0.0, w * math.log(24 / 44), w * math.log(24 / 44)],
            [0.0, 0.0, w * math.log(52 / 88), w * math.log(52 / 88)],
        ]
    )
    assert tuple(deltas.shape) == (4, 4)
    assert torch.allclose(deltas, expected, atol=1e-5)

    # masks are grouped per level and per anchor size: side 44 // 4 = 11 and 60 // 4 = 15
    assert nested_shapes(gt_masks) == [[(2, 11, 11), (1, 15, 15)], [(1, 11, 11), None]]
    assert gt_masks[0][0].dtype == torch.bool
    # location (image, h, w) of each mask, taken from the anchors' indexes
    assert nested_tolist(gt_mask_inds) == [
        [[[0, 8, 8], [0, 8, 9]], [[0, 8, 8]]],
        [[[0, 4, 4]], None],
    ]
    # the masks cover the image columns [0, 30): the crop of anchor [10, 54) has bins of 4 pixels
    assert gt_masks[0][0][0].sum(dim=0).tolist() == [11] * 5 + [0] * 6
    assert gt_masks[0][0][1].sum(dim=0).tolist() == [11] * 4 + [0] * 7
    assert gt_masks[0][1][0].sum(dim=0).tolist() == [15] * 7 + [0] * 8


def test_get_ground_truth_anchor_matching_two_boxes_is_background():
    model = make_model()
    anchors, units, indexes = one_image_anchors()
    target = make_target([BOX_SMALL, [21.0, 21, 45, 45]], [2, 1])
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [target]
    )
    assert num_fg == 0
    assert class_info[0].tolist() == [[0.0, 0.0, 0.0]] * 6
    assert class_info[1].tolist() == [True] * 6
    assert tuple(delta_info[0].shape) == (0, 4)
    assert delta_info[1].tolist() == [False] * 6
    assert mask_info[0] == [[None, None], [None, None]]
    assert mask_info[1] == [[None, None], [None, None]]


def test_get_ground_truth_small_box_falls_back_to_smallest_anchor():
    model = make_model()
    anchors, units, indexes = one_image_anchors()
    # side 4: twice the side is below the smallest anchor (44 - 4), which then still matches
    target = make_target([[30.0, 30, 34, 34]], [1])
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [target]
    )
    assert num_fg == 2
    assert delta_info[1].tolist() == [True, False, True, False, False, False]
    assert class_info[0][:, 1].tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert class_info[0].sum().item() == 2.0
    w = 0.75 * math.log(4 / 44)
    expected = torch.tensor([[0.0, 0.0, w, w], [1.5 * (32 - 36) / 44, 0.0, w, w]])
    assert torch.allclose(delta_info[0], expected, atol=1e-5)
    assert nested_shapes(mask_info[0]) == [[(2, 11, 11), None], [None, None]]
    assert nested_tolist(mask_info[1]) == [[[[0, 8, 8], [0, 8, 9]], None], [None, None]]


def test_get_ground_truth_without_instances():
    model = make_model()
    anchors, units, indexes = one_image_anchors()
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [make_target([], [])]
    )
    assert num_fg == 0
    assert tuple(class_info[0].shape) == (6, NUM_CLASSES)
    assert class_info[0].sum().item() == 0.0
    assert class_info[1].tolist() == [True] * 6
    assert delta_info[0] is None
    assert delta_info[1].tolist() == [False] * 6
    assert mask_info[0] == [[None, None], [None, None]]
    assert mask_info[1] == [[None, None], [None, None]]


def test_get_ground_truth_two_images_concatenates_and_sets_image_index():
    model = make_model()
    anchors0, units0, indexes0 = one_image_anchors()
    anchors1, units1, indexes1 = one_image_anchors()
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors0, anchors1],
        [units0, units1],
        [indexes0, indexes1],
        [make_target([], []), make_target([BOX_SMALL, BOX_LARGE], [2, 0])],
    )
    assert num_fg == 4
    assert tuple(class_info[0].shape) == (12, NUM_CLASSES)
    assert class_info[1].tolist() == [True] * 12
    assert delta_info[1].tolist() == [False] * 6 + [True, True, True, False, True, False]
    assert tuple(delta_info[0].shape) == (4, 4)
    # the image entry of the mask locations is the position of the image in the batch
    assert nested_tolist(mask_info[1]) == [
        [[[1, 8, 8], [1, 8, 9]], [[1, 8, 8]]],
        [[[1, 4, 4]], None],
    ]
    assert nested_shapes(mask_info[0]) == [[(2, 11, 11), (1, 15, 15)], [(1, 11, 11), None]]


def test_get_ground_truth_with_masks_off_has_no_mask_targets():
    model = make_model("MODEL.MASK_ON", False)
    anchors, units, indexes = one_image_anchors()
    target = make_target([BOX_SMALL, BOX_LARGE], [2, 0])
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [target]
    )
    assert num_fg == 4
    assert delta_info[1].tolist() == [True, True, True, False, True, False]
    assert mask_info[0] == [[None, None], [None, None]]
    assert mask_info[1] == [[None, None], [None, None]]


def test_get_ground_truth_bipyramid_doubles_mask_size_per_level():
    model = make_model("MODEL.TENSOR_MASK.BIPYRAMID_ON", True)
    anchors, units, indexes = one_image_anchors()
    target = make_target([BOX_SMALL, BOX_LARGE], [2, 0])
    mask_info = model.get_ground_truth([anchors], [units], [indexes], [target])[2]
    assert nested_shapes(mask_info[0]) == [[(2, 11, 11), (1, 15, 15)], [(1, 22, 22), None]]
    assert nested_tolist(mask_info[1]) == [
        [[[0, 8, 8], [0, 8, 9]], [[0, 8, 8]]],
        [[[0, 4, 4]], None],
    ]


# --------------------------------------------------------------------------- losses


def zero_predictions(logit=0.0):
    """Head outputs for one image, 6 anchors: level 0 is 1x2 with 2 anchors, level 1 is 1x1."""
    logits = [
        torch.full((1, 2 * NUM_CLASSES, 1, 2), logit),
        torch.full((1, 2 * NUM_CLASSES, 1, 1), logit),
    ]
    deltas = [torch.zeros((1, 8, 1, 2)), torch.zeros((1, 8, 1, 1))]
    masks = [
        [torch.zeros((1, 121, 12, 12)), torch.zeros((1, 225, 12, 12))],
        [torch.zeros((1, 121, 6, 6)), torch.zeros((1, 225, 6, 6))],
    ]
    return logits, deltas, masks


def test_losses_with_zero_predictions_match_closed_form():
    model = make_model()
    anchors, units, indexes = one_image_anchors()
    target = make_target([BOX_SMALL, BOX_LARGE], [2, 0])
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [target]
    )
    logits, deltas, masks = zero_predictions()
    losses = model.losses(class_info, delta_info, mask_info, num_fg, logits, deltas, masks)
    assert sorted(losses) == ["loss_box_reg", "loss_cls", "loss_mask"]
    for value in losses.values():
        assert tuple(value.shape) == ()

    # focal loss (alpha 0.3, gamma 3) at logit 0: log(2) / 3 per entry, weighted 0.3 for the
    # 4 positive entries and 0.7 for the 14 negative ones, divided by the 4 foreground anchors
    expected_cls = (4 * 0.3 + 14 * 0.7) * math.log(2) / 3 / 4
    assert losses["loss_cls"].item() == pytest.approx(expected_cls, rel=1e-5)
    # L1 distance of the zero deltas to the targets
    expected_box = delta_info[0].abs().sum().item() / 4
    assert expected_box == pytest.approx(0.7396405, rel=1e-5)
    assert losses["loss_box_reg"].item() == pytest.approx(expected_box, rel=1e-5)
    # binary cross entropy at logit 0, positives weighted 1.5, each mask weighted 2 / side**2
    expected_mask = 0.0
    for level in mask_info[0]:
        for gt in level:
            if gt is not None:
                side = gt.shape[-1]
                pos = int(gt.sum().item())
                neg = gt.numel() - pos
                expected_mask += (1.5 * pos + neg) * math.log(2) * 2.0 / side**2
    expected_mask /= 4
    assert losses["loss_mask"].item() == pytest.approx(expected_mask, rel=1e-5)
    assert losses["loss_mask"].item() == pytest.approx(1.6576338, rel=1e-4)


def test_losses_without_foreground_normalize_by_one():
    model = make_model()
    anchors, units, indexes = one_image_anchors()
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [make_target([], [])]
    )
    logits, deltas, masks = zero_predictions()
    losses = model.losses(class_info, delta_info, mask_info, num_fg, logits, deltas, masks)
    assert sorted(losses) == ["loss_box_reg", "loss_cls", "loss_mask"]
    assert losses["loss_cls"].item() == pytest.approx(18 * 0.7 * math.log(2) / 3, rel=1e-5)
    assert losses["loss_box_reg"].item() == 0.0
    assert losses["loss_mask"].item() == 0.0


def test_losses_depend_on_predicted_logits_and_deltas():
    model = make_model()
    anchors, units, indexes = one_image_anchors()
    target = make_target([BOX_SMALL, BOX_LARGE], [2, 0])
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [target]
    )
    logits, deltas, masks = zero_predictions(logit=-2.0)
    deltas = [d + 1.0 for d in deltas]
    losses = model.losses(class_info, delta_info, mask_info, num_fg, logits, deltas, masks)

    def softplus(x):
        return math.log1p(math.exp(x))

    # positives: -logsigmoid(3 * -2) / 3 * 0.3, negatives: -logsigmoid(3 * 2) / 3 * 0.7
    expected_cls = (4 * 0.3 * softplus(6.0) + 14 * 0.7 * softplus(-6.0)) / 3 / 4
    assert losses["loss_cls"].item() == pytest.approx(expected_cls, rel=1e-5)
    expected_box = (1.0 - delta_info[0]).abs().sum().item() / 4
    assert losses["loss_box_reg"].item() == pytest.approx(expected_box, rel=1e-5)


def test_losses_with_masks_off_have_no_mask_loss():
    model = make_model("MODEL.MASK_ON", False)
    anchors, units, indexes = one_image_anchors()
    target = make_target([BOX_SMALL, BOX_LARGE], [2, 0])
    class_info, delta_info, mask_info, num_fg = model.get_ground_truth(
        [anchors], [units], [indexes], [target]
    )
    logits, deltas, _ = zero_predictions()
    losses = model.losses(class_info, delta_info, mask_info, num_fg, logits, deltas, None)
    assert sorted(losses) == ["loss_box_reg", "loss_cls"]
    expected_cls = (4 * 0.3 + 14 * 0.7) * math.log(2) / 3 / 4
    assert losses["loss_cls"].item() == pytest.approx(expected_cls, rel=1e-5)
    assert losses["loss_box_reg"].item() == pytest.approx(0.7396405, rel=1e-5)


# --------------------------------------------------------------------------- inference_single_image


def single_image_inputs():
    anchors = Boxes(
        torch.tensor(
            [[10.0, 10, 54, 54], [12, 10, 56, 54], [2, 2, 62, 62], [40, 40, 100, 100]]
        )
    )
    indexes = torch.tensor([[0, 0, 1, 2, 0], [0, 0, 1, 3, 0], [0, 0, 2, 2, 1], [1, 0, 0, 1, 1]])
    logits = torch.tensor(
        [[2.0, -9.0, -9.0], [1.0, -9.0, 0.5], [-9.0, -9.0, -9.0], [-9.0, 3.0, -2.9]]
    )
    deltas = torch.zeros(4, 4)
    masks = [
        [
            torch.arange(121 * 16, dtype=torch.float32).reshape(121, 4, 4) / 1000 - 1,
            torch.zeros(225, 4, 4),
        ],
        [torch.zeros(121, 2, 2), torch.full((225, 2, 2), 2.0)],
    ]
    return logits, deltas, masks, anchors, indexes


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def test_inference_single_image_thresholds_sorts_and_suppresses_per_class():
    model = make_model()
    logits, deltas, masks, anchors, indexes = single_image_inputs()
    result, mask_info = model.inference_single_image(
        logits, deltas, masks, anchors, indexes, (64, 80)
    )
    result_masks, result_anchors = mask_info
    assert isinstance(result, Instances)
    assert result.image_size == (64, 80)
    # anchor 1 / class 0 (score 0.73) overlaps anchor 0 / class 0 and is suppressed, the same
    # anchor with class 2 stays; scores of sigmoid(-9) are below the threshold 0.05,
    # sigmoid(-2.9) = 0.052 is above it
    assert result.pred_classes.tolist() == [1, 0, 2, 2]
    assert result.scores.tolist() == pytest.approx(
        [sigmoid(3.0), sigmoid(2.0), sigmoid(0.5), sigmoid(-2.9)], rel=1e-5
    )
    expected_boxes = [
        [40.0, 40.0, 100.0, 100.0],
        [10.0, 10.0, 54.0, 54.0],
        [12.0, 10.0, 56.0, 54.0],
        [40.0, 40.0, 100.0, 100.0],
    ]
    # zero deltas leave the anchors as they are, and nothing is clipped to the image here
    assert torch.allclose(result.pred_boxes.tensor, torch.tensor(expected_boxes), atol=1e-4)
    assert isinstance(result_anchors, Boxes)
    assert torch.allclose(result_anchors.tensor, torch.tensor(expected_boxes), atol=1e-4)

    # one soft mask per detection, read at the detection's (level, h, w, anchor) index
    assert [tuple(m.shape) for m in result_masks] == [(1, 15, 15), (1, 11, 11), (1, 11, 11), (1, 15, 15)]
    assert torch.allclose(result_masks[0], torch.full((1, 15, 15), sigmoid(2.0)), atol=1e-6)
    assert torch.allclose(result_masks[3], torch.full((1, 15, 15), sigmoid(2.0)), atol=1e-6)
    channels = torch.arange(121, dtype=torch.float32)
    at_1_2 = torch.sigmoid((channels * 16 + 6) / 1000 - 1).view(1, 11, 11)
    at_1_3 = torch.sigmoid((channels * 16 + 7) / 1000 - 1).view(1, 11, 11)
    assert torch.allclose(result_masks[1], at_1_2, atol=1e-6)
    assert torch.allclose(result_masks[2], at_1_3, atol=1e-6)


def test_inference_single_image_nothing_above_threshold():
    model = make_model()
    _, deltas, masks, anchors, indexes = single_image_inputs()
    result, mask_info = model.inference_single_image(
        torch.full((4, 3), -9.0), deltas, masks, anchors, indexes, (64, 80)
    )
    assert len(result) == 0
    assert result.image_size == (64, 80)
    assert tuple(result.pred_boxes.tensor.shape) == (0, 4)
    assert tuple(result.scores.shape) == (0,)
    assert tuple(result.pred_classes.shape) == (0,)
    assert mask_info[0] == []
    assert tuple(mask_info[1].tensor.shape) == (0, 4)


def test_inference_single_image_applies_deltas_with_box_weights():
    model = make_model()
    logits, deltas, masks, anchors, indexes = single_image_inputs()
    # weights (1.5, 1.5, 0.75, 0.75): dx = 1.5 moves the centre one anchor width (60) right,
    # dy = -1.5 one height up, dw = 0.75 * log(2) doubles the width
    deltas[3] = torch.tensor([1.5, -1.5, 0.75 * math.log(2), 0.0])
    result, mask_info = model.inference_single_image(
        logits, deltas, masks, anchors, indexes, (64, 80)
    )
    assert result.pred_classes.tolist() == [1, 0, 2, 2]
    expected = torch.tensor(
        [
            [70.0, -20.0, 190.0, 40.0],
            [10.0, 10.0, 54.0, 54.0],
            [12.0, 10.0, 56.0, 54.0],
            [70.0, -20.0, 190.0, 40.0],
        ]
    )
    assert torch.allclose(result.pred_boxes.tensor, expected, atol=1e-3)
    # the anchors returned for the masks are not moved
    assert torch.allclose(mask_info[1].tensor[0], torch.tensor([40.0, 40.0, 100.0, 100.0]))


def test_inference_single_image_topk_and_detection_limits():
    logits, deltas, masks, anchors, indexes = single_image_inputs()
    model = make_model("MODEL.TENSOR_MASK.TOPK_CANDIDATES_TEST", 2)
    result, mask_info = model.inference_single_image(
        logits.clone(), deltas, masks, anchors, indexes, (64, 80)
    )
    assert result.pred_classes.tolist() == [1, 0]
    assert result.scores.tolist() == pytest.approx([sigmoid(3.0), sigmoid(2.0)], rel=1e-5)
    assert len(mask_info[0]) == 2

    model = make_model("TEST.DETECTIONS_PER_IMAGE", 1)
    result, mask_info = model.inference_single_image(
        logits.clone(), deltas, masks, anchors, indexes, (64, 80)
    )
    assert result.pred_classes.tolist() == [1]
    assert result.pred_boxes.tensor.tolist() == [[40.0, 40.0, 100.0, 100.0]]
    assert [tuple(m.shape) for m in mask_info[0]] == [(1, 15, 15)]


def test_inference_single_image_score_and_nms_thresholds_from_config():
    logits, deltas, masks, anchors, indexes = single_image_inputs()
    model = make_model("MODEL.TENSOR_MASK.SCORE_THRESH_TEST", 0.7)
    result, _ = model.inference_single_image(
        logits.clone(), deltas, masks, anchors, indexes, (64, 80)
    )
    # 0.95, 0.88 and 0.73 pass; the third is the overlapping anchor of class 0
    assert result.pred_classes.tolist() == [1, 0]

    model = make_model(
        "MODEL.TENSOR_MASK.SCORE_THRESH_TEST", 0.7, "MODEL.TENSOR_MASK.NMS_THRESH_TEST", 0.95
    )
    result, _ = model.inference_single_image(
        logits.clone(), deltas, masks, anchors, indexes, (64, 80)
    )
    assert result.pred_classes.tolist() == [1, 0, 0]
    assert result.scores.tolist() == pytest.approx(
        [sigmoid(3.0), sigmoid(2.0), sigmoid(1.0)], rel=1e-5
    )


def test_inference_single_image_with_masks_off_returns_no_masks():
    model = make_model("MODEL.MASK_ON", False)
    logits, deltas, _, anchors, indexes = single_image_inputs()
    result, mask_info = model.inference_single_image(
        logits, deltas, [None, None], anchors, indexes, (64, 80)
    )
    assert result.pred_classes.tolist() == [1, 0, 2, 2]
    assert mask_info[0] == []
    assert mask_info[1] is None


# --------------------------------------------------------------------------- inference


def batch_inputs():
    """Two images; level 0 is 1x2 with 2 anchors per cell, level 1 is 1x1 with 2 anchors."""
    logits = [torch.full((2, 6, 1, 2), -9.0), torch.full((2, 6, 1, 1), -9.0)]
    # channel = anchor * classes + class
    logits[0][0, 1 * 3 + 2, 0, 1] = 2.0  # image 0: level 0, w = 1, anchor 1, class 2
    logits[1][1, 0 * 3 + 1, 0, 0] = 1.0  # image 1: level 1, anchor 0, class 1
    deltas = [torch.zeros((2, 8, 1, 2)), torch.zeros((2, 8, 1, 1))]
    masks = [
        [torch.zeros((2, 121, 1, 2)), torch.zeros((2, 225, 1, 2))],
        [torch.zeros((2, 121, 1, 1)), torch.zeros((2, 225, 1, 1))],
    ]
    masks[0][1][0, :, 0, 1] = 1.0
    masks[0][1][1, :, 0, 1] = -3.0
    masks[1][0][0, :, 0, 0] = 5.0
    masks[1][0][1, :, 0, 0] = -1.0
    anchors, indexes = [], []
    for _ in range(2):
        anchors.append(
            [
                Boxes(
                    torch.tensor(
                        [[0.0, 0, 44, 44], [0, 0, 60, 60], [4, 0, 48, 44], [4, 0, 64, 60]]
                    )
                ),
                Boxes(torch.tensor([[0.0, 0, 88, 88], [0, 0, 120, 120]])),
            ]
        )
        indexes.append(
            [
                torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 0, 0, 1, 1]]),
                torch.tensor([[1, 0, 0, 0, 0], [1, 0, 0, 0, 1]]),
            ]
        )
    images = ImageList(torch.zeros(2, 3, 16, 16), [(16, 12), (9, 16)])
    return logits, deltas, masks, anchors, indexes, images


def test_inference_returns_one_result_per_image():
    model = make_model()
    logits, deltas, masks, anchors, indexes, images = batch_inputs()
    results = model.inference(logits, deltas, masks, anchors, indexes, images)
    assert len(results) == 2

    first, (first_masks, first_anchors) = results[0]
    assert first.image_size == (16, 12)
    assert first.pred_classes.tolist() == [2]
    assert first.scores.tolist() == pytest.approx([sigmoid(2.0)], rel=1e-5)
    assert first.pred_boxes.tensor.tolist() == [[4.0, 0.0, 64.0, 60.0]]
    assert first_anchors.tensor.tolist() == [[4.0, 0.0, 64.0, 60.0]]
    assert [tuple(m.shape) for m in first_masks] == [(1, 15, 15)]
    assert torch.allclose(first_masks[0], torch.full((1, 15, 15), sigmoid(1.0)), atol=1e-6)

    second, (second_masks, second_anchors) = results[1]
    assert second.image_size == (9, 16)
    assert second.pred_classes.tolist() == [1]
    assert second.scores.tolist() == pytest.approx([sigmoid(1.0)], rel=1e-5)
    assert second.pred_boxes.tensor.tolist() == [[0.0, 0.0, 88.0, 88.0]]
    assert second_anchors.tensor.tolist() == [[0.0, 0.0, 88.0, 88.0]]
    assert [tuple(m.shape) for m in second_masks] == [(1, 11, 11)]
    assert torch.allclose(second_masks[0], torch.full((1, 11, 11), sigmoid(-1.0)), atol=1e-6)


def test_inference_rejects_anchor_lists_of_another_batch_size():
    model = make_model()
    logits, deltas, masks, anchors, indexes, _ = batch_inputs()
    images = ImageList(torch.zeros(1, 3, 16, 16), [(16, 16)])
    with pytest.raises(AssertionError):
        model.inference(logits, deltas, masks, anchors, indexes, images)


# --------------------------------------------------------------------------- forward


def test_forward_eval_untrained_head_predicts_nothing_above_default_threshold():
    model = make_model().eval()
    with torch.no_grad():
        outputs = model(
            [
                {"image": torch.zeros(3, 32, 32), "height": 64, "width": 96},
                {"image": torch.zeros(3, 16, 24)},
            ]
        )
    assert len(outputs) == 2
    assert sorted(outputs[0]) == ["instances"]
    assert isinstance(outputs[0]["instances"], Instances)
    # the requested output size, or the size of the image itself
    assert outputs[0]["instances"].image_size == (64, 96)
    assert outputs[1]["instances"].image_size == (16, 24)
    # the classification bias starts at a prior of 0.01, below the threshold 0.05
    assert len(outputs[0]["instances"]) == 0
    assert len(outputs[1]["instances"]) == 0


def test_forward_eval_scores_every_anchor_at_the_prior_and_rescales_boxes():
    model = make_model(
        "MODEL.TENSOR_MASK.SCORE_THRESH_TEST", 0.005,
        "MODEL.TENSOR_MASK.NMS_THRESH_TEST", 1.0,
        "TEST.DETECTIONS_PER_IMAGE", 1000,
    ).eval()
    with torch.no_grad():
        outputs = model([{"image": torch.zeros(3, 32, 32), "height": 64, "width": 96}])
    inst = outputs[0]["instances"]
    assert inst.image_size == (64, 96)

    # anchors: sides 44 and 60 centred on every 4th pixel, sides 88 and 120 on every 8th,
    # clipped to the 32 x 32 image and scaled to 64 x 96; each of them once per class
    expected = []
    for stride, sides in ((4, (44, 60)), (8, (88, 120))):
        for y in range(0, 32, stride):
            for x in range(0, 32, stride):
                for side in sides:
                    box = (
                        max(x - side / 2, 0.0) * 3,
                        max(y - side / 2, 0.0) * 2,
                        min(x + side / 2, 32.0) * 3,
                        min(y + side / 2, 32.0) * 2,
                    )
                    for cls in range(NUM_CLASSES):
                        expected.append((cls,) + box)
    assert len(inst) == len(expected) == 480
    got = [
        (cls,) + tuple(round(v, 3) for v in box)
        for cls, box in zip(inst.pred_classes.tolist(), inst.pred_boxes.tensor.tolist())
    ]
    assert sorted(got) == sorted(expected)
    assert torch.allclose(inst.scores, torch.full((480,), 0.01), atol=1e-6)
    assert tuple(inst.pred_masks.shape) == (480, 64, 96)


def test_forward_training_losses_of_untrained_head():
    model = make_model()
    assert model.training
    target = make_target([[52.0, 52, 76, 76]], [1], size=(128, 128), left=128)
    losses = model([{"image": torch.zeros(3, 128, 128), "instances": target}])
    assert sorted(losses) == ["loss_box_reg", "loss_cls", "loss_mask"]

    def softplus(x):
        return math.log1p(math.exp(x))

    # five anchors of side 44 are foreground: the one centred on the box and its 4 neighbours
    num_fg = 5
    entries = (32 * 32 * 2 + 16 * 16 * 2) * NUM_CLASSES
    prior_logit = -math.log(99)
    expected_cls = (
        num_fg * 0.3 * softplus(-3 * prior_logit)
        + (entries - num_fg) * 0.7 * softplus(3 * prior_logit)
    ) / 3 / num_fg
    assert losses["loss_cls"].item() == pytest.approx(expected_cls, rel=1e-3)
    expected_box = (10 * 0.75 * math.log(44 / 24) + 4 * 1.5 * 4 / 44) / num_fg
    assert losses["loss_box_reg"].item() == pytest.approx(expected_box, rel=1e-4)
    # mask logits are zero and every target pixel is set: 1.5 * log(2) * 2 per anchor
    assert losses["loss_mask"].item() == pytest.approx(3 * math.log(2), rel=1e-4)
    assert losses["loss_cls"].requires_grad


def test_forward_training_without_ground_truth_has_only_classification_loss():
    model = make_model()
    target = make_target([], [], size=(32, 32))
    losses = model([{"image": torch.zeros(3, 32, 32), "instances": target}])
    assert sorted(losses) == ["loss_box_reg", "loss_cls", "loss_mask"]
    entries = (8 * 8 * 2 + 4 * 4 * 2) * NUM_CLASSES
    expected_cls = entries * 0.7 * math.log1p(math.exp(-3 * math.log(99))) / 3
    assert losses["loss_cls"].item() == pytest.approx(expected_cls, rel=1e-3)
    assert losses["loss_box_reg"].item() == 0.0
    assert losses["loss_mask"].item() == 0.0
