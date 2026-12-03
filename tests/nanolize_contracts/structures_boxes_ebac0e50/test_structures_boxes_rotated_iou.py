import math
import pytest
import torch

from detectron2.structures import RotatedBoxes, pairwise_iou_rotated
from detectron2.structures.rotated_boxes import pairwise_iou


def rb(rows):
    return RotatedBoxes(torch.tensor(rows, dtype=torch.float32, device="cpu"))


@pytest.mark.parametrize("iou_func", [pairwise_iou, pairwise_iou_rotated])
def test_axis_aligned_boxes_give_the_plain_iou_matrix(iou_func):
    boxes1 = rb([[0.5, 0.5, 1.0, 1.0, 0.0], [0.5, 0.5, 1.0, 1.0, 0.0]])
    boxes2 = rb(
        [
            [0.5, 0.5, 1.0, 1.0, 0.0],
            [0.25, 0.5, 0.5, 1.0, 0.0],
            [0.5, 0.25, 1.0, 0.5, 0.0],
            [0.25, 0.25, 0.5, 0.5, 0.0],
            [0.75, 0.75, 0.5, 0.5, 0.0],
            [1.0, 1.0, 1.0, 1.0, 0.0],
        ]
    )
    ious = iou_func(boxes1, boxes2)
    assert isinstance(ious, torch.Tensor)
    assert tuple(ious.shape) == (2, 6)
    row = [1.0, 0.5, 0.5, 0.25, 0.25, 0.25 / (2 - 0.25)]
    assert torch.allclose(ious, torch.tensor([row, row]), atol=1e-6)
    swapped = iou_func(boxes2, boxes1)
    assert tuple(swapped.shape) == (6, 2)
    assert torch.allclose(swapped, ious.t(), atol=1e-6)


def test_rotation_by_45_degrees():
    boxes1 = rb(
        [
            [1, 1, math.sqrt(2), math.sqrt(2), 45],
            [1, 1, 2 * math.sqrt(2), 2 * math.sqrt(2), -45],
        ]
    )
    boxes2 = rb([[1, 1, 2, 2, 0]])
    ious = pairwise_iou(boxes1, boxes2)
    assert tuple(ious.shape) == (2, 1)
    assert torch.allclose(ious, torch.tensor([[0.5], [0.5]]), atol=1e-5)


def test_same_region_under_different_angles_has_iou_one():
    base = rb([[5, 3, 4, 2, 90]])
    others = rb(
        [
            [5, 3, 4, 2, 90],
            [5, 3, 4, 2, -90],
            [5, 3, 4, 2, 270],
            [5, 3, 2, 4, 0],
            [5, 3, 2, 4, 180],
            [5, 3, 4, 2, 0],
        ]
    )
    ious = pairwise_iou(base, others)
    assert tuple(ious.shape) == (1, 6)
    # the last box is the same rectangle lying down: a 2x2 overlap of two 4x2 boxes
    expected = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 4.0 / 12.0]])
    assert torch.allclose(ious, expected, atol=1e-5)


def test_orthogonal_boxes_with_common_center():
    ious = pairwise_iou(rb([[5, 5, 10, 6, 55]]), rb([[5, 5, 10, 6, -35]]))
    expected = (6.0 * 6.0) / (6.0 * 6.0 + 4.0 * 6.0 + 4.0 * 6.0)
    assert tuple(ious.shape) == (1, 1)
    assert ious.item() == pytest.approx(expected, abs=1e-5)


def test_disjoint_and_touching_rotated_boxes_have_iou_zero():
    boxes1 = rb([[3, 3, 8, 2, -45.0], [160.0, 153.0, 230.0, 23.0, -37.0], [0, 0, 2, 2, 0]])
    boxes2 = rb([[6, 0, 8, 2, -45.0], [190.0, 127.0, 80.0, 21.0, -46.0], [50, 50, 2, 2, 30]])
    ious = pairwise_iou(boxes1, boxes2)
    assert tuple(ious.shape) == (3, 3)
    assert ious[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert ious[1, 1].item() == pytest.approx(0.0, abs=1e-6)
    assert ious[2, 2].item() == pytest.approx(0.0, abs=1e-6)
    assert ious[2, 1].item() == pytest.approx(0.0, abs=1e-6)
    assert float(ious.min()) >= 0.0


def test_zero_area_boxes_have_iou_zero():
    ious = pairwise_iou(rb([[1, 1, 0, 0, 0], [1, 1, 2, 2, 0]]), rb([[1, 1, 0, 0, 0]]))
    assert ious.tolist() == [[0.0], [0.0]]


def test_nearly_identical_large_boxes():
    boxes1 = rb([[299.500000, 417.370422, 600.000000, 364.259186, 27.1828]])
    boxes2 = rb([[299.500000, 417.370422, 600.000000, 364.259155, 27.1828]])
    ious = pairwise_iou(boxes1, boxes2)
    assert ious.item() == pytest.approx(364.259155 / 364.259186, abs=1e-5)


def test_diagonal_of_many_separate_boxes():
    num1, num2 = 6, 9
    boxes1 = rb([[5 + 20 * i, 5 + 20 * i, 10, 10, 0] for i in range(num1)])
    boxes2 = rb([[5 + 20 * i, 5 + 20 * i, 10, 1 + 9 * i / num2, 0] for i in range(num2)])
    ious = pairwise_iou(boxes1, boxes2)
    assert tuple(ious.shape) == (num1, num2)
    expected = torch.zeros(num1, num2)
    for i in range(num1):
        expected[i][i] = (1 + 9 * i / num2) / 10.0
    assert torch.allclose(ious, expected, atol=1e-5)


def test_no_boxes_gives_an_empty_axis():
    some = rb([[5, 3, 4, 2, 0], [5, 3, 4, 2, 30], [1, 1, 2, 2, 0]])
    none = RotatedBoxes([])
    assert tuple(pairwise_iou(none, some).shape) == (0, 3)
    assert tuple(pairwise_iou(some, none).shape) == (3, 0)
    assert tuple(pairwise_iou_rotated(none, some).shape) == (0, 3)
    assert tuple(pairwise_iou_rotated(some, none).shape) == (3, 0)


def test_both_public_names_agree_and_leave_inputs_unchanged():
    boxes1 = rb([[5, 3, 4, 2, 30], [1, 1, 2, 6, -45]])
    boxes2 = rb([[5, 3, 4, 2, 0], [2, 2, 3, 3, 15], [1, 1, 2, 6, 135]])
    first = pairwise_iou(boxes1, boxes2)
    second = pairwise_iou_rotated(boxes1, boxes2)
    assert tuple(first.shape) == (2, 3)
    assert torch.allclose(first, second, atol=1e-7)
    # a box rotated by 180 degrees covers the same region
    assert first[1, 2].item() == pytest.approx(1.0, abs=1e-5)
    # values observed on the original
    expected = torch.tensor([[0.6233, 0.0216, 0.0], [0.0, 0.1709, 1.0]])
    assert torch.allclose(first, expected, atol=2e-4)
    assert boxes1.tensor.tolist() == [[5.0, 3.0, 4.0, 2.0, 30.0], [1.0, 1.0, 2.0, 6.0, -45.0]]
    assert len(boxes2) == 3
