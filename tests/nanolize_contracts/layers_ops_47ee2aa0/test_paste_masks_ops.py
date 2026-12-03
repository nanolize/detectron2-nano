# paste_masks_in_image on the CPU.
import pytest
import torch

from detectron2.layers import paste_masks_in_image
from detectron2.layers.mask_ops import paste_masks_in_image as paste_from_module
from detectron2.structures import Boxes

T = torch.tensor
CPU = torch.device("cpu")


def ones(n=1, side=2):
    return torch.ones(n, side, side, device=CPU)


def test_paste_full_mask_into_its_box():
    out = paste_masks_in_image(ones(), T([[1.0, 1, 3, 3]]), (5, 5))
    assert out.dtype == torch.bool
    assert out.shape == (1, 5, 5)
    assert out.int().tolist() == [
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    ]


def test_paste_image_shape_is_height_then_width():
    out = paste_masks_in_image(ones(2), T([[0.0, 0, 2, 2], [2, 1, 4, 3]]), (3, 4))
    assert out.shape == (2, 3, 4)
    assert out.int().tolist() == [
        [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]],
        [[0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],
    ]


def test_paste_threshold_on_both_sides_of_the_mask_value():
    half = ones() * 0.5
    box = T([[1.0, 1, 3, 3]])
    at = paste_masks_in_image(half, box, (4, 5), threshold=0.5)
    above = paste_masks_in_image(half, box, (4, 5), threshold=0.51)
    assert at.int().tolist() == [
        [[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 0]]
    ]
    assert above.shape == (1, 4, 5)
    assert above.dtype == torch.bool
    assert not above.any()


def test_paste_default_threshold_is_one_half():
    half = ones() * 0.5
    box = T([[1.0, 1, 3, 3]])
    default = paste_masks_in_image(half, box, (4, 5))
    assert default.int().sum().item() == 4
    assert torch.equal(default, paste_masks_in_image(half, box, (4, 5), threshold=0.5))
    below = paste_masks_in_image(ones() * 0.49, box, (4, 5))
    assert below.int().sum().item() == 0


def test_paste_negative_threshold_gives_soft_uint8_masks():
    out = paste_masks_in_image(ones() * 0.5, T([[1.0, 1, 3, 3]]), (4, 5), threshold=-1)
    assert out.dtype == torch.uint8
    assert out.tolist() == [
        [[0, 0, 0, 0, 0], [0, 127, 127, 0, 0], [0, 127, 127, 0, 0], [0, 0, 0, 0, 0]]
    ]


def test_paste_interpolates_the_mask():
    gradient = T([[[0.0, 1], [0, 1]]])
    box = T([[0.0, 0, 4, 4]])
    binary = paste_masks_in_image(gradient, box, (4, 4))
    assert binary.int().tolist() == [[[0, 0, 1, 1]] * 4]
    soft = paste_masks_in_image(gradient, box, (4, 4), threshold=-1)
    assert soft.tolist() == [
        [[0, 47, 143, 143], [0, 63, 191, 191], [0, 63, 191, 191], [0, 47, 143, 143]]
    ]


def test_paste_box_with_fractional_corners():
    out = paste_masks_in_image(ones(), T([[0.5, 0.5, 2.5, 2.5]]), (4, 4), threshold=-1)
    assert out.tolist() == [
        [[63, 127, 63, 0], [127, 255, 127, 0], [63, 127, 63, 0], [0, 0, 0, 0]]
    ]


def test_paste_box_reaching_beyond_the_image_is_cut():
    out = paste_masks_in_image(ones(), T([[3.0, 3, 8, 8]]), (5, 5))
    assert out.shape == (1, 5, 5)
    assert out.int().tolist() == [
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 1, 1],
        ]
    ]


def test_paste_no_masks():
    out = paste_masks_in_image(torch.zeros(0, 2, 2), torch.zeros(0, 4), (4, 5))
    assert out.shape == (0, 4, 5)
    assert out.dtype == torch.uint8


def test_paste_accepts_boxes_structure_and_integer_masks():
    expected = paste_masks_in_image(ones(), T([[1.0, 1, 3, 3]]), (5, 5))
    assert expected.int().sum().item() == 4
    from_boxes = paste_masks_in_image(ones(), Boxes(T([[1.0, 1, 3, 3]])), (5, 5))
    assert torch.equal(from_boxes, expected)
    from_uint8 = paste_masks_in_image(
        torch.ones(1, 2, 2, dtype=torch.uint8), T([[1.0, 1, 3, 3]]), (5, 5)
    )
    assert torch.equal(from_uint8, expected)


def test_paste_refuses_masks_that_are_not_square():
    with pytest.raises(AssertionError, match="Only square mask predictions are supported"):
        paste_masks_in_image(torch.ones(1, 2, 3), T([[1.0, 1, 3, 3]]), (5, 5))


def test_paste_refuses_a_different_number_of_boxes():
    with pytest.raises(AssertionError):
        paste_masks_in_image(torch.ones(2, 2, 2), T([[1.0, 1, 3, 3]]), (5, 5))


def test_paste_repeated_call_and_module_path_give_the_same_masks():
    masks = ones(2, 4)
    boxes = T([[0.0, 0, 3, 3], [1, 2, 5, 4]])
    first = paste_masks_in_image(masks, boxes, (5, 6))
    second = paste_from_module(masks, boxes, (5, 6))
    assert first.shape == (2, 5, 6)
    assert first.int().sum(dim=(1, 2)).tolist() == [9, 8]
    assert torch.equal(first, second)
    assert torch.equal(masks, ones(2, 4))
    assert torch.equal(boxes, T([[0.0, 0, 3, 3], [1, 2, 5, 4]]))
