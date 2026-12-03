"""Loss and inference logic of BaseMaskRCNNHead, driven through subclasses that
only implement the public ``layers`` hook."""
import math

import pytest
import torch

from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling import BaseMaskRCNNHead
from detectron2.structures import BitMasks, Boxes, Instances, PolygonMasks
from detectron2.utils.events import EventStorage


class IdentityMaskHead(BaseMaskRCNNHead):
    """A head whose prediction is its input, so that logits are fully controlled."""

    def layers(self, x):
        return x


def softplus(v):
    return math.log1p(math.exp(v))


def checkerboard():
    return torch.tensor([[True, False], [False, True]])


def train_instances(masks, classes=None, box=(0.0, 0.0, 2.0, 2.0), image_size=(2, 2)):
    n = len(masks)
    fields = {
        "proposal_boxes": Boxes(torch.tensor([list(box)] * n, dtype=torch.float32)),
        "gt_masks": BitMasks(torch.stack(masks)),
    }
    if classes is not None:
        fields["gt_classes"] = torch.tensor(classes)
    return Instances(image_size, **fields)


def test_base_head_defaults_and_abstract_layers():
    head = BaseMaskRCNNHead()
    assert isinstance(head, torch.nn.Module)
    assert head.loss_weight == 1.0
    assert head.vis_period == 0
    assert list(head.parameters()) == []
    with pytest.raises(NotImplementedError):
        head.layers(torch.zeros(1, 1, 2, 2))
    with pytest.raises(NotImplementedError):
        head(torch.zeros(1, 1, 2, 2), [])


def test_base_head_keeps_constructor_arguments():
    head = BaseMaskRCNNHead(loss_weight=0.25, vis_period=7)
    assert head.loss_weight == 0.25
    assert head.vis_period == 7


def test_base_head_rejects_positional_arguments():
    with pytest.raises(TypeError):
        BaseMaskRCNNHead(2.0)


def test_base_from_config_reads_vis_period():
    cfg = get_cfg()
    shape = ShapeSpec(channels=3, height=7, width=7)
    assert BaseMaskRCNNHead.from_config(cfg, shape) == {"vis_period": 0}
    cfg.VIS_PERIOD = 20
    assert BaseMaskRCNNHead.from_config(cfg, shape) == {"vis_period": 20}
    head = IdentityMaskHead(cfg, shape)
    assert head.vis_period == 20
    assert head.loss_weight == 1.0


def test_training_loss_zero_logits_is_log_two():
    head = IdentityMaskHead()
    assert head.training is True
    logits = torch.zeros(1, 3, 2, 2)
    with EventStorage():
        out = head(logits, [train_instances([checkerboard()], classes=[1])])
    assert sorted(out) == ["loss_mask"]
    assert out["loss_mask"].shape == ()
    assert out["loss_mask"].item() == pytest.approx(math.log(2.0), abs=1e-6)


def test_training_loss_class_agnostic_exact_value():
    # logits for a single (agnostic) class; gt mask is the checkerboard
    head = IdentityMaskHead()
    logits = torch.tensor([[[[2.0, -1.0], [3.0, -2.0]]]])
    with EventStorage() as storage:
        out = head(logits, [train_instances([checkerboard()])])
        latest = storage.latest()
    # BCE with logits: target 1 -> softplus(-x), target 0 -> softplus(x)
    expected = (softplus(-2.0) + softplus(-1.0) + softplus(3.0) + softplus(2.0)) / 4
    assert out["loss_mask"].item() == pytest.approx(expected, abs=1e-5)
    # predictions (logit > 0): [[1, 0], [1, 0]] against gt [[1, 0], [0, 1]]
    assert latest["mask_rcnn/accuracy"][0] == pytest.approx(0.5)
    assert latest["mask_rcnn/false_positive"][0] == pytest.approx(0.5)
    assert latest["mask_rcnn/false_negative"][0] == pytest.approx(0.5)


def test_training_loss_uses_logits_of_gt_class():
    head = IdentityMaskHead()
    logits = torch.zeros(2, 3, 2, 2)
    logits[0, 2] = 4.0  # gt class of instance 0
    logits[0, 0] = -50.0  # ignored
    logits[1, 0] = -4.0  # gt class of instance 1
    logits[1, 1] = 50.0  # ignored
    ones = torch.ones(2, 2, dtype=torch.bool)
    zeros = torch.zeros(2, 2, dtype=torch.bool)
    with EventStorage() as storage:
        out = head(logits, [train_instances([ones, zeros], classes=[2, 0])])
        latest = storage.latest()
    assert out["loss_mask"].item() == pytest.approx(softplus(-4.0), abs=1e-6)
    assert latest["mask_rcnn/accuracy"][0] == pytest.approx(1.0)
    assert latest["mask_rcnn/false_positive"][0] == pytest.approx(0.0)
    assert latest["mask_rcnn/false_negative"][0] == pytest.approx(0.0)

    # swapping the gt classes selects the other channels
    with EventStorage() as storage:
        swapped = head(logits, [train_instances([ones, zeros], classes=[0, 1])])
        latest = storage.latest()
    assert swapped["loss_mask"].item() == pytest.approx(50.0, abs=1e-4)
    assert latest["mask_rcnn/accuracy"][0] == pytest.approx(0.0)
    assert latest["mask_rcnn/false_positive"][0] == pytest.approx(1.0)
    assert latest["mask_rcnn/false_negative"][0] == pytest.approx(1.0)


def test_training_loss_is_scaled_by_loss_weight():
    logits = torch.tensor([[[[2.0, -1.0], [3.0, -2.0]]]])
    with EventStorage():
        base = IdentityMaskHead()(logits, [train_instances([checkerboard()])])
        weighted = IdentityMaskHead(loss_weight=3.0)(logits, [train_instances([checkerboard()])])
        zero = IdentityMaskHead(loss_weight=0.0)(logits, [train_instances([checkerboard()])])
    assert weighted["loss_mask"].item() == pytest.approx(3.0 * base["loss_mask"].item(), rel=1e-6)
    assert zero["loss_mask"].item() == 0.0


def test_training_loss_over_several_images_skips_empty_ones():
    head = IdentityMaskHead()
    ones = torch.ones(2, 2, dtype=torch.bool)
    zeros = torch.zeros(2, 2, dtype=torch.bool)
    empty = Instances(
        (2, 2),
        proposal_boxes=Boxes(torch.zeros(0, 4)),
        gt_masks=BitMasks(torch.zeros(0, 2, 2, dtype=torch.bool)),
        gt_classes=torch.zeros(0, dtype=torch.int64),
    )
    logits = torch.zeros(3, 2, 2, 2)
    logits[0, 1] = 1.0
    logits[1, 0] = 2.0
    logits[2, 1] = -3.0
    instances = [
        train_instances([ones], classes=[1]),
        empty,
        train_instances([zeros, ones], classes=[0, 1]),
    ]
    with EventStorage():
        out = head(logits, instances)
    expected = (softplus(-1.0) + softplus(2.0) + softplus(3.0)) / 3
    assert out["loss_mask"].item() == pytest.approx(expected, abs=1e-5)


def test_training_loss_without_any_instance_is_zero_and_logs_nothing():
    head = IdentityMaskHead(loss_weight=2.0)
    logits = torch.zeros(0, 3, 2, 2, requires_grad=True)
    empty = Instances(
        (2, 2),
        proposal_boxes=Boxes(torch.zeros(0, 4)),
        gt_masks=BitMasks(torch.zeros(0, 2, 2, dtype=torch.bool)),
        gt_classes=torch.zeros(0, dtype=torch.int64),
    )
    with EventStorage() as storage:
        out = head(logits, [empty, empty])
        latest = storage.latest()
        out_no_images = head(logits, [])
    assert out["loss_mask"].item() == 0.0
    assert out["loss_mask"].requires_grad
    assert out_no_images["loss_mask"].item() == 0.0
    assert latest == {}


def test_training_loss_crops_gt_mask_to_proposal_box():
    # 4x4 image whose left half is foreground; the proposal covers the top-left 2x2
    # block (all foreground) and is rasterized at the 2x2 prediction resolution.
    head = IdentityMaskHead()
    gt = torch.zeros(4, 4, dtype=torch.bool)
    gt[:, :2] = True
    logits = torch.full((1, 1, 2, 2), 5.0)
    with EventStorage():
        inside = head(
            logits, [train_instances([gt], box=(0.0, 0.0, 2.0, 2.0), image_size=(4, 4))]
        )
        outside = head(
            logits, [train_instances([gt], box=(2.0, 0.0, 4.0, 2.0), image_size=(4, 4))]
        )
    assert inside["loss_mask"].item() == pytest.approx(softplus(-5.0), abs=1e-6)
    assert outside["loss_mask"].item() == pytest.approx(softplus(5.0), abs=1e-5)


def test_training_loss_with_polygon_masks():
    head = IdentityMaskHead()
    # a rectangle covering the left half of a 4x4 box
    polygons = PolygonMasks([[[0.0, 0.0, 2.0, 0.0, 2.0, 4.0, 0.0, 4.0]]])
    instances = Instances(
        (4, 4),
        proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0]])),
        gt_masks=polygons,
        gt_classes=torch.tensor([0]),
    )
    logits = torch.zeros(1, 1, 4, 4)
    logits[..., :2] = 6.0
    logits[..., 2:] = -6.0
    with EventStorage() as storage:
        out = head(logits, [instances])
        latest = storage.latest()
    assert out["loss_mask"].item() == pytest.approx(softplus(-6.0), abs=1e-6)
    assert latest["mask_rcnn/accuracy"][0] == pytest.approx(1.0)


def test_training_statistics_are_recorded_per_call_at_storage_iteration():
    head = IdentityMaskHead()
    ones = torch.ones(2, 2, dtype=torch.bool)
    with EventStorage(start_iter=5) as storage:
        head(torch.full((1, 1, 2, 2), 1.0), [train_instances([ones])])
        storage.step()
        head(torch.full((1, 1, 2, 2), -1.0), [train_instances([ones])])
        accuracy = storage.history("mask_rcnn/accuracy").values()
        false_negative = storage.history("mask_rcnn/false_negative").values()
        false_positive = storage.history("mask_rcnn/false_positive").values()
    assert [(pytest.approx(v), it) for v, it in [(1.0, 5), (0.0, 6)]] == list(accuracy)
    assert [(pytest.approx(v), it) for v, it in [(0.0, 5), (1.0, 6)]] == list(false_negative)
    # no background pixel at all: the rate stays 0
    assert [(pytest.approx(v), it) for v, it in [(0.0, 5), (0.0, 6)]] == list(false_positive)


def test_training_requires_square_predictions():
    head = IdentityMaskHead()
    with EventStorage():
        with pytest.raises(AssertionError, match="Mask prediction must be square!"):
            head(torch.zeros(1, 1, 2, 3), [train_instances([checkerboard()])])


def test_training_with_vis_period_still_returns_loss():
    head = IdentityMaskHead(vis_period=1)
    logits = torch.tensor([[[[2.0, -1.0], [3.0, -2.0]]]])
    with EventStorage():
        out = head(logits, [train_instances([checkerboard()])])
    expected = (softplus(-2.0) + softplus(-1.0) + softplus(3.0) + softplus(2.0)) / 4
    assert out["loss_mask"].item() == pytest.approx(expected, abs=1e-5)


def test_inference_selects_predicted_class_and_splits_per_image():
    head = IdentityMaskHead()
    head.eval()
    logits = torch.arange(3 * 2 * 2 * 2, dtype=torch.float32).reshape(3, 2, 2, 2) - 10.0
    first = Instances((8, 8), pred_classes=torch.tensor([1, 0]))
    second = Instances((8, 8), pred_classes=torch.tensor([1]))
    out = head(logits, [first, second])
    assert len(out) == 2
    assert out[0].pred_masks.shape == (2, 1, 2, 2)
    assert out[1].pred_masks.shape == (1, 1, 2, 2)
    assert torch.allclose(out[0].pred_masks[0, 0], torch.sigmoid(logits[0, 1]))
    assert torch.allclose(out[0].pred_masks[1, 0], torch.sigmoid(logits[1, 0]))
    assert torch.allclose(out[1].pred_masks[0, 0], torch.sigmoid(logits[2, 1]))
    assert out[0].pred_masks[0, 0, 0, 0].item() == pytest.approx(1 / (1 + math.exp(6.0)), abs=1e-7)
    # the field is added to the instances that were passed in
    assert first.has("pred_masks") and second.has("pred_masks")
    assert out[0].pred_classes.tolist() == [1, 0]


def test_inference_class_agnostic_ignores_classes():
    head = IdentityMaskHead()
    head.eval()
    logits = torch.tensor([[[[0.0, 2.0], [-2.0, 100.0]]], [[[-100.0, 1.0], [0.5, -0.5]]]])
    out = head(logits, [Instances((4, 4), pred_boxes=Boxes(torch.zeros(2, 4)))])
    assert len(out) == 1
    masks = out[0].pred_masks
    assert masks.shape == (2, 1, 2, 2)
    assert torch.allclose(masks, torch.sigmoid(logits))
    assert masks[0, 0, 0, 0].item() == 0.5
    assert masks[0, 0, 1, 1].item() == 1.0
    assert masks[1, 0, 0, 0].item() == 0.0
    assert masks[0, 0, 0, 1].item() == pytest.approx(1 / (1 + math.exp(-2.0)), abs=1e-6)


def test_inference_without_detections_gives_empty_masks():
    head = IdentityMaskHead()
    head.eval()
    logits = torch.zeros(0, 3, 2, 2)
    empty = Instances((4, 4), pred_classes=torch.zeros(0, dtype=torch.int64))
    out = head(logits, [empty])
    assert len(out) == 1
    assert out[0].pred_masks.shape == (0, 1, 2, 2)


def test_mode_switch_changes_what_forward_returns():
    head = IdentityMaskHead()
    logits = torch.zeros(1, 1, 2, 2)
    with EventStorage():
        assert isinstance(head(logits, [train_instances([checkerboard()])]), dict)
        head.eval()
        result = head(logits, [Instances((2, 2), pred_classes=torch.tensor([0]))])
        assert isinstance(result, list)
        assert result[0].pred_masks.tolist() == [[[[0.5, 0.5], [0.5, 0.5]]]]
        head.train()
        again = head(logits, [train_instances([checkerboard()])])
    assert again["loss_mask"].item() == pytest.approx(math.log(2.0), abs=1e-6)
