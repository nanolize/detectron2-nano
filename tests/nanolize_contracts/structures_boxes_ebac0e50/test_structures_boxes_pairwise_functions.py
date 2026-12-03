import pytest
import torch

from detectron2.structures import Boxes, pairwise_ioa, pairwise_iou, pairwise_point_box_distance


def unit_and_parts():
    boxes1 = Boxes(torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]], device="cpu"))
    boxes2 = Boxes(
        torch.tensor(
            [
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.5, 1.0],
                [0.0, 0.0, 1.0, 0.5],
                [0.0, 0.0, 0.5, 0.5],
                [0.5, 0.5, 1.0, 1.0],
                [0.5, 0.5, 1.5, 1.5],
            ],
            device="cpu",
        )
    )
    return boxes1, boxes2


def test_pairwise_iou_matrix_of_all_pairs():
    boxes1, boxes2 = unit_and_parts()
    ious = pairwise_iou(boxes1, boxes2)
    assert tuple(ious.shape) == (2, 6)
    row = [1.0, 0.5, 0.5, 0.25, 0.25, 0.25 / (2 - 0.25)]
    assert torch.allclose(ious, torch.tensor([row, row]))
    # IoU is symmetric: swapping the arguments transposes the matrix
    swapped = pairwise_iou(boxes2, boxes1)
    assert tuple(swapped.shape) == (6, 2)
    assert torch.allclose(swapped, ious.t())


def test_pairwise_iou_values_for_partial_overlap():
    a = Boxes([[0.0, 0.0, 4.0, 4.0], [10.0, 10.0, 12.0, 14.0]])
    b = Boxes([[2.0, 2.0, 6.0, 6.0], [0.0, 0.0, 4.0, 4.0], [11.0, 12.0, 20.0, 20.0]])
    ious = pairwise_iou(a, b)
    expected = [
        [4.0 / (16.0 + 16.0 - 4.0), 1.0, 0.0],
        [0.0, 0.0, 2.0 / (8.0 + 72.0 - 2.0)],
    ]
    assert tuple(ious.shape) == (2, 3)
    for got_row, exp_row in zip(ious.tolist(), expected):
        assert got_row == pytest.approx(exp_row, abs=1e-6)
    assert len(ious.tolist()) == 2


def test_pairwise_iou_is_zero_without_overlap_and_for_empty_boxes():
    a = Boxes([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [3.0, 3.0, 3.0, 5.0]])
    b = Boxes([[1.0, 0.0, 2.0, 1.0], [5.0, 5.0, 6.0, 6.0], [0.0, 0.0, 0.0, 0.0]])
    ious = pairwise_iou(a, b)
    # touching edges, far apart, zero-area boxes: all exactly 0 and never NaN
    assert ious.tolist() == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert pairwise_iou(a[1], a[1]).tolist() == [[0.0]]


def test_pairwise_iou_with_no_boxes_has_an_empty_axis():
    some = Boxes([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 2.0, 2.0]])
    none = Boxes([])
    assert tuple(pairwise_iou(none, some).shape) == (0, 2)
    assert tuple(pairwise_iou(some, none).shape) == (2, 0)
    assert tuple(pairwise_iou(none, none).shape) == (0, 0)
    assert tuple(pairwise_ioa(none, some).shape) == (0, 2)
    assert tuple(pairwise_ioa(some, none).shape) == (2, 0)


def test_pairwise_iou_does_not_change_its_inputs():
    a = Boxes([[0.0, 0.0, 4.0, 4.0]])
    b = Boxes([[2.0, 2.0, 6.0, 6.0]])
    first = pairwise_iou(a, b).tolist()
    second = pairwise_iou(a, b).tolist()
    assert first == second
    assert first[0] == pytest.approx([1.0 / 7.0], abs=1e-6)
    assert a.tensor.tolist() == [[0.0, 0.0, 4.0, 4.0]]
    assert b.tensor.tolist() == [[2.0, 2.0, 6.0, 6.0]]


def test_pairwise_ioa_divides_by_area_of_second_boxes():
    boxes1, boxes2 = unit_and_parts()
    ioas = pairwise_ioa(boxes1, boxes2)
    assert tuple(ioas.shape) == (2, 6)
    row = [1.0, 1.0, 1.0, 1.0, 1.0, 0.25]
    assert torch.allclose(ioas, torch.tensor([row, row]))


def test_pairwise_ioa_is_not_symmetric():
    big = Boxes([[0.0, 0.0, 4.0, 4.0]])
    small = Boxes([[1.0, 1.0, 2.0, 3.0], [3.0, 3.0, 5.0, 5.0], [8.0, 8.0, 9.0, 9.0]])
    over_small = pairwise_ioa(big, small)
    assert tuple(over_small.shape) == (1, 3)
    assert over_small.tolist() == [[1.0, 0.25, 0.0]]
    over_big = pairwise_ioa(small, big)
    assert tuple(over_big.shape) == (3, 1)
    assert over_big.tolist() == [[0.125], [0.0625], [0.0]]
    # the same pairs as IoU, for comparison
    ious = pairwise_iou(big, small)
    assert ious.tolist()[0] == pytest.approx([2.0 / 16.0, 1.0 / 19.0, 0.0], abs=1e-6)


def test_pairwise_ioa_is_zero_for_empty_second_box():
    a = Boxes([[0.0, 0.0, 4.0, 4.0]])
    b = Boxes([[1.0, 1.0, 1.0, 3.0], [4.0, 0.0, 6.0, 4.0]])
    assert pairwise_ioa(a, b).tolist() == [[0.0, 0.0]]


def test_point_box_distance_is_left_top_right_bottom():
    points = torch.tensor([[1.0, 2.0], [5.0, 5.0], [0.0, 0.0]], device="cpu")
    boxes = Boxes([[0.0, 0.0, 4.0, 4.0], [1.0, 2.0, 3.0, 8.0]])
    dist = pairwise_point_box_distance(points, boxes)
    assert tuple(dist.shape) == (3, 2, 4)
    assert dist.tolist() == [
        # inside the first box: all positive; on the corner of the second: zeros on two edges
        [[1.0, 2.0, 3.0, 2.0], [0.0, 0.0, 2.0, 6.0]],
        # right of and below the first box: negative right/bottom distances
        [[5.0, 5.0, -1.0, -1.0], [4.0, 3.0, -2.0, 3.0]],
        [[0.0, 0.0, 4.0, 4.0], [-1.0, -2.0, 3.0, 8.0]],
    ]


def test_point_box_distance_with_no_points_or_no_boxes():
    boxes = Boxes([[0.0, 0.0, 4.0, 4.0], [1.0, 2.0, 3.0, 8.0]])
    assert tuple(pairwise_point_box_distance(torch.zeros(0, 2), boxes).shape) == (0, 2, 4)
    points = torch.tensor([[1.0, 2.0]], device="cpu")
    assert tuple(pairwise_point_box_distance(points, Boxes([])).shape) == (1, 0, 4)
    one = pairwise_point_box_distance(points, boxes[1])
    assert one.tolist() == [[[0.0, 0.0, 2.0, 6.0]]]
