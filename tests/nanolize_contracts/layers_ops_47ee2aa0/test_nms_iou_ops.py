# nms, batched_nms, nms_rotated, batched_nms_rotated and pairwise_iou_rotated on the CPU.
import pytest
import torch

from detectron2.layers import batched_nms, batched_nms_rotated, nms, nms_rotated
from detectron2.layers.rotated_boxes import pairwise_iou_rotated

T = torch.tensor


def boxes_xyxy():
    # IoU(0, 1) = 81 / 119 = 0.6807; box 3 repeats box 0; box 2 is far away
    return T([[0.0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0, 0, 10, 10.0]])


def boxes_rotated():
    # the same four boxes as (x_ctr, y_ctr, w, h, angle); box 3 is box 0 turned by 90 degrees
    return T([[5.0, 5, 10, 10, 0], [6, 6, 10, 10, 0], [25, 25, 10, 10, 0], [5, 5, 10, 10, 90.0]])


def scores():
    return T([0.9, 0.8, 0.7, 0.6])


def kept(keep):
    assert keep.dtype == torch.int64
    return keep.tolist()


def test_nms_keeps_by_score_and_threshold():
    assert kept(nms(boxes_xyxy(), scores(), 0.5)) == [0, 2]
    assert kept(nms(boxes_xyxy(), scores(), 0.7)) == [0, 1, 2]
    assert kept(nms(torch.zeros(0, 4), torch.zeros(0), 0.5)) == []


def test_batched_nms_one_class_is_plain_nms():
    assert kept(batched_nms(boxes_xyxy(), scores(), T([0, 0, 0, 0]), 0.5)) == [0, 2]
    assert kept(batched_nms(boxes_xyxy(), scores(), T([3, 3, 3, 3]), 0.5)) == [0, 2]


def test_batched_nms_does_not_suppress_across_classes():
    assert kept(batched_nms(boxes_xyxy(), scores(), T([0, 1, 0, 1]), 0.5)) == [0, 1, 2]
    assert kept(batched_nms(boxes_xyxy(), scores(), T([0, 1, 2, 3]), 0.5)) == [0, 1, 2, 3]


def test_batched_nms_result_is_sorted_by_decreasing_score():
    keep = batched_nms(boxes_xyxy(), T([0.1, 0.8, 0.7, 0.6]), T([0, 1, 0, 0]), 0.5)
    assert kept(keep) == [1, 2, 3]


def test_batched_nms_threshold_on_both_sides_of_the_iou():
    two = boxes_xyxy()[:2]
    assert kept(batched_nms(two, scores()[:2], T([0, 0]), 0.68)) == [0]
    assert kept(batched_nms(two, scores()[:2], T([0, 0]), 0.69)) == [0, 1]


def test_batched_nms_accepts_half_and_integer_boxes():
    assert kept(batched_nms(boxes_xyxy().half(), scores(), T([0, 1, 0, 1]), 0.5)) == [0, 1, 2]
    assert kept(batched_nms(boxes_xyxy().int(), scores(), T([0, 0, 0, 0]), 0.5)) == [0, 2]


def test_batched_nms_empty_input():
    keep = batched_nms(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.int64), 0.5)
    assert keep.shape == (0,)
    assert kept(keep) == []


def test_batched_nms_refuses_boxes_that_do_not_have_four_columns():
    with pytest.raises(AssertionError):
        batched_nms(torch.zeros(2, 5), torch.zeros(2), torch.zeros(2, dtype=torch.int64), 0.5)


def test_batched_nms_leaves_its_arguments_unchanged():
    boxes, s, idxs = boxes_xyxy(), scores(), T([0, 1, 0, 1])
    assert kept(batched_nms(boxes, s, idxs, 0.5)) == [0, 1, 2]
    assert torch.equal(boxes, boxes_xyxy())
    assert torch.equal(s, scores())
    assert idxs.tolist() == [0, 1, 0, 1]
    assert kept(batched_nms(boxes, s, idxs, 0.5)) == [0, 1, 2]


def test_nms_rotated_agrees_with_nms_at_zero_degrees():
    assert kept(nms_rotated(boxes_rotated(), scores(), 0.5)) == [0, 2]
    assert kept(nms_rotated(boxes_rotated()[:2], scores()[:2], 0.68)) == [0]
    assert kept(nms_rotated(boxes_rotated()[:2], scores()[:2], 0.69)) == [0, 1]


def test_nms_rotated_result_is_sorted_by_decreasing_score():
    assert kept(nms_rotated(boxes_rotated(), T([0.1, 0.2, 0.3, 0.4]), 0.5)) == [3, 2]


def test_nms_rotated_ignores_the_orientation_of_equal_regions():
    # (5, 3, 4, 2, -90), (5, 3, 4, 2, 90) and (5, 3, 2, 4, 0) cover the same region
    boxes = T([[5.0, 3, 4, 2, -90], [5, 3, 4, 2, 90], [5, 3, 2, 4, 0], [5, 3, 4, 2, 0.0]])
    assert kept(nms_rotated(boxes, T([0.5, 0.6, 0.7, 0.4]), 0.5)) == [2, 3]


def test_nms_rotated_empty_input():
    keep = nms_rotated(torch.zeros(0, 5), torch.zeros(0), 0.5)
    assert keep.shape == (0,)
    assert kept(keep) == []


def test_batched_nms_rotated_classes():
    assert kept(batched_nms_rotated(boxes_rotated(), scores(), T([0, 0, 0, 0]), 0.5)) == [0, 2]
    assert kept(batched_nms_rotated(boxes_rotated(), scores(), T([0, 1, 0, 1]), 0.5)) == [0, 1, 2]


def test_batched_nms_rotated_negative_coordinates():
    boxes = T([[-5.0, -5, 10, 10, 0], [-4, -4, 10, 10, 0], [-5, -5, 10, 10, 0]])
    assert kept(batched_nms_rotated(boxes, T([0.9, 0.8, 0.7]), T([0, 0, 1]), 0.5)) == [0, 2]
    assert kept(batched_nms_rotated(boxes, T([0.9, 0.8, 0.7]), T([0, 0, 0]), 0.5)) == [0]


def test_batched_nms_rotated_accepts_half_boxes():
    keep = batched_nms_rotated(boxes_rotated().half(), scores(), T([0, 1, 0, 1]), 0.5)
    assert kept(keep) == [0, 1, 2]


def test_batched_nms_rotated_empty_input():
    keep = batched_nms_rotated(
        torch.zeros(0, 5), torch.zeros(0), torch.zeros(0, dtype=torch.int64), 0.5
    )
    assert keep.shape == (0,)
    assert kept(keep) == []


def test_batched_nms_rotated_refuses_boxes_that_do_not_have_five_columns():
    with pytest.raises(AssertionError):
        batched_nms_rotated(
            torch.zeros(2, 4), torch.zeros(2), torch.zeros(2, dtype=torch.int64), 0.5
        )


def test_batched_nms_rotated_leaves_its_boxes_unchanged():
    boxes = boxes_rotated()
    assert kept(batched_nms_rotated(boxes, scores(), T([0, 1, 0, 1]), 0.5)) == [0, 1, 2]
    assert torch.equal(boxes, boxes_rotated())
    assert kept(batched_nms_rotated(boxes, scores(), T([0, 1, 0, 1]), 0.5)) == [0, 1, 2]


def test_pairwise_iou_rotated_matrix():
    iou = pairwise_iou_rotated(boxes_rotated(), boxes_rotated())
    v = 81.0 / 119.0
    expected = T([[1.0, v, 0.0, 1.0], [v, 1.0, 0.0, v], [0.0, 0.0, 1.0, 0.0], [1.0, v, 0.0, 1.0]])
    assert iou.shape == (4, 4)
    assert torch.allclose(iou, expected, atol=1e-5)


def test_pairwise_iou_rotated_partial_overlaps():
    first = T([[0.5, 0.5, 1, 1, 0.0]])
    second = T(
        [
            [0.25, 0.5, 0.5, 1, 0],
            [0.5, 0.25, 1, 0.5, 0],
            [0.25, 0.25, 0.5, 0.5, 0],
            [0.5, 0.5, 1, 1, 45],
            [3, 3, 1, 1, 0.0],
        ]
    )
    iou = pairwise_iou_rotated(first, second)
    assert iou.shape == (1, 5)
    assert torch.allclose(iou, T([[0.5, 0.5, 0.25, 0.7071068, 0.0]]), atol=1e-5)
    assert torch.allclose(pairwise_iou_rotated(second, first), iou.t(), atol=1e-5)


def test_pairwise_iou_rotated_orthogonal_boxes():
    iou = pairwise_iou_rotated(T([[5.0, 5, 10, 6, 55.0]]), T([[5.0, 5, 10, 6, -35.0]]))
    assert iou.shape == (1, 1)
    assert torch.allclose(iou, T([[0.4285714]]), atol=1e-5)


def test_pairwise_iou_rotated_empty_area_and_touching_boxes():
    assert pairwise_iou_rotated(T([[1.0, 1, 0, 0, 0.0]]), T([[1.0, 1, 2, 2, 0.0]])).tolist() == [
        [0.0]
    ]
    assert pairwise_iou_rotated(T([[1.0, 1, 2, 2, 0.0]]), T([[3.0, 1, 2, 2, 0.0]])).tolist() == [
        [0.0]
    ]


def test_pairwise_iou_rotated_without_boxes():
    assert pairwise_iou_rotated(torch.zeros(0, 5), torch.zeros(3, 5)).shape == (0, 3)
    assert pairwise_iou_rotated(torch.zeros(2, 5), torch.zeros(0, 5)).shape == (2, 0)
    assert pairwise_iou_rotated(torch.zeros(0, 5), torch.zeros(0, 5)).shape == (0, 0)
