"""Heatmap loss and inference logic of BaseKeypointRCNNHead, driven through
subclasses that only implement the public ``layers`` hook."""
import math

import pytest
import torch

from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling import BaseKeypointRCNNHead
from detectron2.structures import Boxes, Instances, Keypoints
from detectron2.utils.events import EventStorage

SKIPPED = "kpts_num_skipped_batches"
LOG16 = math.log(16.0)


class IdentityKeypointHead(BaseKeypointRCNNHead):
    """A head whose prediction is its input, so that logits are fully controlled."""

    def layers(self, x):
        return x


def train_instances(keypoints, box=(0.0, 0.0, 4.0, 4.0)):
    n = len(keypoints)
    return Instances(
        (4, 4),
        proposal_boxes=Boxes(torch.tensor([list(box)] * n, dtype=torch.float32).reshape(n, 4)),
        gt_keypoints=Keypoints(torch.tensor(keypoints, dtype=torch.float32).reshape(n, -1, 3)),
    )


def no_instances(num_keypoints):
    return Instances(
        (4, 4),
        proposal_boxes=Boxes(torch.zeros(0, 4)),
        gt_keypoints=Keypoints(torch.zeros(0, num_keypoints, 3)),
    )


def test_constructor_defaults_and_abstract_layers():
    head = BaseKeypointRCNNHead(num_keypoints=5)
    assert isinstance(head, torch.nn.Module)
    assert head.num_keypoints == 5
    assert head.loss_weight == 1.0
    assert head.loss_normalizer == 1.0
    assert list(head.parameters()) == []
    with pytest.raises(NotImplementedError):
        head.layers(torch.zeros(1, 5, 4, 4))
    with pytest.raises(NotImplementedError):
        head(torch.zeros(1, 5, 4, 4), [])


def test_constructor_keeps_arguments():
    head = BaseKeypointRCNNHead(num_keypoints=3, loss_weight=0.5, loss_normalizer="visible")
    assert head.num_keypoints == 3
    assert head.loss_weight == 0.5
    assert head.loss_normalizer == "visible"
    assert BaseKeypointRCNNHead(num_keypoints=3, loss_normalizer=2.5).loss_normalizer == 2.5


def test_constructor_requires_num_keypoints():
    with pytest.raises(TypeError):
        BaseKeypointRCNNHead()
    with pytest.raises(TypeError):
        BaseKeypointRCNNHead(5)


@pytest.mark.parametrize("normalizer", [2, "invisible", None])
def test_constructor_rejects_normalizer_that_is_neither_float_nor_visible(normalizer):
    with pytest.raises(AssertionError):
        BaseKeypointRCNNHead(num_keypoints=3, loss_normalizer=normalizer)


def test_from_config_defaults_normalize_by_visible_keypoints():
    cfg = get_cfg()
    shape = ShapeSpec(channels=4)
    assert BaseKeypointRCNNHead.from_config(cfg, shape) == {
        "loss_weight": 1.0,
        "num_keypoints": 17,
        "loss_normalizer": "visible",
    }


def test_from_config_static_normalizer():
    cfg = get_cfg()
    cfg.MODEL.ROI_KEYPOINT_HEAD.NORMALIZE_LOSS_BY_VISIBLE_KEYPOINTS = False
    assert BaseKeypointRCNNHead.from_config(cfg, ShapeSpec(channels=4)) == {
        "loss_weight": 1.0,
        "num_keypoints": 17,
        "loss_normalizer": 17 * 512 * 0.25,
    }
    cfg.MODEL.ROI_KEYPOINT_HEAD.NUM_KEYPOINTS = 3
    cfg.MODEL.ROI_KEYPOINT_HEAD.LOSS_WEIGHT = 2.0
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 8
    cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = 0.5
    assert BaseKeypointRCNNHead.from_config(cfg, ShapeSpec(channels=4)) == {
        "loss_weight": 2.0,
        "num_keypoints": 3,
        "loss_normalizer": 12.0,
    }
    head = IdentityKeypointHead(cfg, ShapeSpec(channels=4))
    assert head.num_keypoints == 3
    assert head.loss_weight == 2.0
    assert head.loss_normalizer == 12.0


def test_training_loss_uniform_logits_normalized_by_visible():
    head = IdentityKeypointHead(num_keypoints=2, loss_normalizer="visible")
    assert head.training is True
    logits = torch.zeros(1, 2, 4, 4)
    with EventStorage():
        out = head(logits, [train_instances([[[1.5, 2.5, 2], [0.5, 0.5, 1]]])])
    assert sorted(out) == ["loss_keypoint"]
    assert out["loss_keypoint"].shape == ()
    # cross entropy of a uniform distribution over 16 cells, averaged over 2 keypoints
    assert out["loss_keypoint"].item() == pytest.approx(LOG16, abs=1e-5)


def test_training_loss_default_normalizer_divides_by_number_of_images():
    logits = torch.zeros(1, 2, 4, 4)
    keypoints = [[[1.5, 2.5, 2], [0.5, 0.5, 1]]]
    with EventStorage():
        one = IdentityKeypointHead(num_keypoints=2)(logits, [train_instances(keypoints)])
        scaled = IdentityKeypointHead(num_keypoints=2, loss_normalizer=4.0)(
            logits, [train_instances(keypoints)]
        )
        two_images = IdentityKeypointHead(num_keypoints=2, loss_normalizer=4.0)(
            logits, [train_instances(keypoints), no_instances(2)]
        )
    # the summed loss of both keypoints divided by (1.0 * 1 image)
    assert one["loss_keypoint"].item() == pytest.approx(2 * LOG16, abs=1e-5)
    assert scaled["loss_keypoint"].item() == pytest.approx(2 * LOG16 / 4, abs=1e-5)
    # an image without instances still counts as an image
    assert two_images["loss_keypoint"].item() == pytest.approx(2 * LOG16 / 8, abs=1e-5)


def test_training_loss_targets_the_heatmap_cell_of_the_keypoint():
    head = IdentityKeypointHead(num_keypoints=1, loss_normalizer="visible")
    cross_entropy_hit = math.log(math.exp(3.0) + 15.0) - 3.0
    cross_entropy_miss = math.log(math.exp(3.0) + 15.0)
    hit = torch.zeros(1, 1, 4, 4)
    hit[0, 0, 2, 1] = 3.0  # row = y, column = x
    miss = torch.zeros(1, 1, 4, 4)
    miss[0, 0, 1, 2] = 3.0
    with EventStorage():
        instances = [train_instances([[[1.5, 2.5, 2]]])]
        loss_hit = head(hit, instances)["loss_keypoint"].item()
        loss_miss = head(miss, instances)["loss_keypoint"].item()
        # the same keypoint in a box of twice the size falls into cell (y=1, x=0)
        big = [train_instances([[[1.5, 2.5, 2]]], box=(0.0, 0.0, 8.0, 8.0))]
        loss_big = head(hit, big)["loss_keypoint"].item()
        shifted = torch.zeros(1, 1, 4, 4)
        shifted[0, 0, 1, 0] = 3.0
        loss_big_hit = head(shifted, big)["loss_keypoint"].item()
    assert loss_hit == pytest.approx(cross_entropy_hit, abs=1e-5)
    assert loss_miss == pytest.approx(cross_entropy_miss, abs=1e-5)
    assert loss_big == pytest.approx(cross_entropy_miss, abs=1e-5)
    assert loss_big_hit == pytest.approx(cross_entropy_hit, abs=1e-5)


def test_training_loss_ignores_invisible_and_outside_keypoints():
    head = IdentityKeypointHead(num_keypoints=4, loss_normalizer="visible")
    logits = torch.zeros(1, 4, 4, 4)
    logits[0, 0, 0, 0] = 2.0  # visible keypoint 0 at cell (0, 0)
    logits[0, 1] = torch.arange(16.0).reshape(4, 4)  # invisible: must not matter
    logits[0, 2, 3, 3] = 9.0  # outside of the box: must not matter
    logits[0, 3, 3, 3] = 1.0  # on the far border of the box: counts for the last cell
    keypoints = [[[0.5, 0.5, 2], [1.5, 1.5, 0], [5.0, 1.0, 2], [4.0, 4.0, 1]]]
    with EventStorage():
        out = head(logits, [train_instances(keypoints)])
    expected = (
        math.log(math.exp(2.0) + 15.0) - 2.0 + math.log(math.exp(1.0) + 15.0) - 1.0
    ) / 2
    assert out["loss_keypoint"].item() == pytest.approx(expected, abs=1e-5)


def test_training_loss_is_scaled_by_loss_weight():
    logits = torch.zeros(2, 1, 4, 4)
    keypoints = [[[1.5, 2.5, 2]], [[3.5, 0.5, 2]]]
    with EventStorage():
        weighted = IdentityKeypointHead(num_keypoints=1, loss_weight=3.0, loss_normalizer=0.5)(
            logits, [train_instances(keypoints)]
        )
        zero = IdentityKeypointHead(num_keypoints=1, loss_weight=0.0)(
            logits, [train_instances(keypoints)]
        )
    assert weighted["loss_keypoint"].item() == pytest.approx(3.0 * 2 * LOG16 / 0.5, abs=1e-4)
    assert zero["loss_keypoint"].item() == 0.0


def test_training_loss_over_several_images():
    head = IdentityKeypointHead(num_keypoints=1, loss_normalizer="visible")
    logits = torch.zeros(3, 1, 4, 4)
    logits[0, 0, 0, 0] = 1.0
    logits[1, 0, 1, 1] = 2.0
    logits[2, 0, 3, 2] = 3.0
    instances = [
        train_instances([[[0.5, 0.5, 2]]]),
        no_instances(1),
        train_instances([[[1.5, 1.5, 2]], [[2.5, 3.5, 2]]]),
    ]
    with EventStorage():
        out = head(logits, instances)
    expected = sum(math.log(math.exp(v) + 15.0) - v for v in (1.0, 2.0, 3.0)) / 3
    assert out["loss_keypoint"].item() == pytest.approx(expected, abs=1e-5)


def test_batches_without_visible_keypoints_give_zero_loss_and_are_counted():
    head = IdentityKeypointHead(num_keypoints=2, loss_normalizer="visible")
    logits = torch.ones(1, 2, 4, 4, requires_grad=True)
    invisible = [[[1.5, 2.5, 0], [0.5, 0.5, 0]]]
    with EventStorage() as storage:
        first = head(logits, [train_instances(invisible)])
        count_first = storage.latest()[SKIPPED][0]
        # a batch with visible keypoints is not counted
        head(logits, [train_instances([[[1.5, 2.5, 2], [0.5, 0.5, 0]]])])
        count_visible = storage.latest()[SKIPPED][0]
        # neither images without instances nor no images at all have a target
        second = head(torch.zeros(0, 2, 4, 4), [no_instances(2)])
        count_second = storage.latest()[SKIPPED][0]
        third = head(torch.zeros(0, 2, 4, 4), [])
        count_third = storage.latest()[SKIPPED][0]
        history = [v for v, it in storage.history(SKIPPED).values()]
        hints = storage.smoothing_hints()
    assert first["loss_keypoint"].item() == 0.0
    assert first["loss_keypoint"].requires_grad
    assert second["loss_keypoint"].item() == 0.0
    assert third["loss_keypoint"].item() == 0.0
    assert count_first >= 1
    assert count_visible == count_first
    assert count_second == count_first + 1
    assert count_third == count_first + 2
    assert history == [count_first, count_first + 1, count_first + 2]
    assert hints[SKIPPED] is False


def test_inference_adds_keypoints_and_heatmaps_per_image():
    head = IdentityKeypointHead(num_keypoints=2)
    head.eval()
    logits = torch.zeros(3, 2, 4, 4)
    logits[0, 0, 2, 1] = 5.0
    logits[0, 1, 0, 3] = 3.0
    logits[1, 0, 3, 3] = 5.0
    logits[1, 1, 0, 0] = 5.0
    logits[2, 0, 1, 2] = 3.0
    logits[2, 1, 2, 0] = 5.0
    first = Instances(
        (8, 8), pred_boxes=Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0], [2.0, 3.0, 6.0, 7.0]]))
    )
    second = Instances((8, 8), pred_boxes=Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0]])))
    out = head(logits, [first, second])
    assert len(out) == 2
    assert out[0].pred_keypoints.shape == (2, 2, 3)
    assert out[1].pred_keypoints.shape == (1, 2, 3)
    assert out[0].pred_keypoint_heatmaps.shape == (2, 2, 4, 4)
    assert out[1].pred_keypoint_heatmaps.shape == (1, 2, 4, 4)
    assert torch.equal(out[0].pred_keypoint_heatmaps, logits[:2])
    assert torch.equal(out[1].pred_keypoint_heatmaps, logits[2:])
    # the score is the peak of the softmax over the 16 cells
    score5 = 1.0 / (1.0 + 15.0 * math.exp(-5.0))
    score3 = 1.0 / (1.0 + 15.0 * math.exp(-3.0))
    assert out[0].pred_keypoints[0].flatten().tolist() == pytest.approx(
        [1.5, 2.5, score5, 3.5, 0.5, score3], abs=1e-4
    )
    # second box is offset by (2, 3)
    assert out[0].pred_keypoints[1].flatten().tolist() == pytest.approx(
        [5.5, 6.5, score5, 2.5, 3.5, score5], abs=1e-4
    )
    assert out[1].pred_keypoints[0].flatten().tolist() == pytest.approx(
        [2.5, 1.5, score3, 0.5, 2.5, score5], abs=1e-4
    )
    assert first.has("pred_keypoints") and second.has("pred_keypoint_heatmaps")


def test_inference_scales_keypoints_to_the_box():
    head = IdentityKeypointHead(num_keypoints=2)
    head.eval()
    logits = torch.zeros(1, 2, 4, 4)
    logits[0, 0, 2, 1] = 5.0
    logits[0, 1, 0, 3] = 3.0
    boxes = Boxes(torch.tensor([[10.0, 20.0, 18.0, 24.0]]))
    out = head(logits, [Instances((32, 32), pred_boxes=boxes)])
    keypoints = out[0].pred_keypoints
    assert keypoints.shape == (1, 2, 3)
    # values observed on the original implementation (bicubic resize to the 4x8 box)
    assert keypoints[0, 0].tolist() == pytest.approx([12.5, 22.5, 0.4957], abs=2e-3)
    assert keypoints[0, 1].tolist() == pytest.approx([17.5, 20.5, 0.7855], abs=2e-3)


def test_inference_output_is_detached_from_the_graph():
    head = IdentityKeypointHead(num_keypoints=1)
    head.eval()
    logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
    boxes = Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0]]))
    out = head(logits, [Instances((4, 4), pred_boxes=boxes)])
    assert out[0].pred_keypoints.requires_grad is False
    assert out[0].pred_keypoint_heatmaps.requires_grad is False
    # all cells tie: the first one wins, with a uniform score
    assert out[0].pred_keypoints[0, 0].tolist() == pytest.approx([0.5, 0.5, 1 / 16], abs=1e-6)


def test_inference_without_detections():
    head = IdentityKeypointHead(num_keypoints=3)
    head.eval()
    empty = Instances((4, 4), pred_boxes=Boxes(torch.zeros(0, 4)))
    out = head(torch.zeros(0, 3, 4, 4), [empty])
    assert len(out) == 1
    assert out[0].pred_keypoints.shape == (0, 3, 3)
    assert out[0].pred_keypoint_heatmaps.shape == (0, 3, 4, 4)


def test_mode_switch_changes_what_forward_returns():
    head = IdentityKeypointHead(num_keypoints=1, loss_normalizer="visible")
    logits = torch.zeros(1, 1, 4, 4)
    boxes = Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0]]))
    with EventStorage():
        assert isinstance(head(logits, [train_instances([[[1.5, 2.5, 2]]])]), dict)
        head.eval()
        result = head(logits, [Instances((4, 4), pred_boxes=boxes)])
        assert isinstance(result, list)
        assert result[0].pred_keypoints.shape == (1, 1, 3)
        head.train()
        again = head(logits, [train_instances([[[1.5, 2.5, 2]]])])
    assert again["loss_keypoint"].item() == pytest.approx(LOG16, abs=1e-5)
