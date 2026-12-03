# ROIAlign, roi_align and ROIAlignRotated on the CPU: values, shapes, dtypes, reprs, refusals.
import pytest
import torch

from detectron2.layers import ROIAlign, ROIAlignRotated, roi_align, roi_align_rotated
from detectron2.layers.roi_align import ROIAlign as ROIAlignFromModule
from detectron2.layers.roi_align import roi_align as roi_align_from_module
from detectron2.layers.roi_align_rotated import ROIAlignRotated as ROIAlignRotatedFromModule

CPU = torch.device("cpu")


def image():
    # 0  1  2  3  4
    # 5  6  7  8  9
    # 10 11 12 13 14
    # 15 16 17 18 19
    # 20 21 22 23 24
    return torch.arange(25, dtype=torch.float32, device=CPU).reshape(1, 1, 5, 5)


def close(output, expected):
    expected = torch.tensor(expected, dtype=output.dtype)
    return output.shape == expected.shape and torch.allclose(output, expected, atol=1e-5)


def test_roi_align_repr():
    assert (
        repr(ROIAlign((7, 7), 0.25, 2))
        == "ROIAlign(output_size=(7, 7), spatial_scale=0.25, sampling_ratio=2, aligned=True)"
    )
    assert (
        repr(ROIAlign(3, 1.0, 0, aligned=False))
        == "ROIAlign(output_size=3, spatial_scale=1.0, sampling_ratio=0, aligned=False)"
    )
    assert (
        repr(ROIAlignFromModule((2, 3), 0.5, 1, True))
        == "ROIAlign(output_size=(2, 3), spatial_scale=0.5, sampling_ratio=1, aligned=True)"
    )


def test_roi_align_is_a_module_without_parameters():
    op = ROIAlign((2, 2), 1.0, 0)
    assert isinstance(op, torch.nn.Module)
    assert list(op.parameters()) == []


def test_roi_align_aligned_and_legacy_values():
    rois = torch.tensor([[0, 1.0, 1, 3, 3]])
    aligned = ROIAlign((2, 2), 1.0, 0)(image(), rois)
    legacy = ROIAlign((2, 2), 1.0, 0, aligned=False)(image(), rois)
    assert close(aligned, [[[[6.0, 7.0], [11.0, 12.0]]]])
    assert close(legacy, [[[[9.0, 10.0], [14.0, 15.0]]]])


def test_roi_align_default_is_aligned():
    rois = torch.tensor([[0, 1.0, 1, 3, 3]])
    default = ROIAlign((2, 2), 1.0, 0)(image(), rois)
    explicit = ROIAlign((2, 2), 1.0, 0, aligned=True)(image(), rois)
    assert close(default, [[[[6.0, 7.0], [11.0, 12.0]]]])
    assert torch.equal(default, explicit)


def test_roi_align_spatial_scale_scales_the_boxes():
    out = ROIAlign((2, 2), 0.5, 0)(image(), torch.tensor([[0, 2.0, 2, 6, 6]]))
    assert close(out, [[[[6.0, 7.0], [11.0, 12.0]]]])


def test_roi_align_int_output_size():
    out = ROIAlign(2, 1.0, 0)(image(), torch.tensor([[0, 1.0, 1, 3, 3]]))
    assert close(out, [[[[6.0, 7.0], [11.0, 12.0]]]])


def test_roi_align_sampling_ratio_and_rectangular_output():
    whole = ROIAlign((1, 1), 1.0, 1)(image(), torch.tensor([[0, 0.0, 0, 5, 5]]))
    assert close(whole, [[[[12.0]]]])
    wide = ROIAlign((1, 2), 1.0, 2)(image(), torch.tensor([[0, 0.0, 0, 4, 2]]))
    assert close(wide, [[[[3.0, 5.0]]]])


def test_roi_align_batch_index_selects_the_image():
    two = torch.cat([image(), image() * 10])
    rois = torch.tensor([[1, 1.0, 1, 3, 3], [0, 1.0, 1, 3, 3], [1, 0, 0, 1, 1]])
    out = ROIAlign((2, 2), 1.0, 0)(two, rois)
    assert close(
        out,
        [
            [[[60.0, 70.0], [110.0, 120.0]]],
            [[[6.0, 7.0], [11.0, 12.0]]],
            [[[0.0, 2.5], [12.5, 15.0]]],
        ],
    )


def test_roi_align_channels_are_pooled_independently():
    inp = torch.cat([image(), image() * 2, -image()], dim=1)
    out = ROIAlign((2, 2), 1.0, 0)(inp, torch.tensor([[0, 1.0, 1, 3, 3]]))
    assert close(
        out,
        [
            [
                [[6.0, 7.0], [11.0, 12.0]],
                [[12.0, 14.0], [22.0, 24.0]],
                [[-6.0, -7.0], [-11.0, -12.0]],
            ]
        ],
    )


def test_roi_align_box_outside_the_image():
    op = ROIAlign((2, 2), 1.0, 0)
    assert close(op(image(), torch.tensor([[0, 10.0, 10, 12, 12]])), [[[[0.0, 0.0], [0.0, 0.0]]]])
    assert close(op(image(), torch.tensor([[0, -2.0, -2, 2, 2]])), [[[[0.0, 0.25], [1.25, 3.0]]]])


def test_roi_align_rois_take_the_dtype_of_the_input():
    op = ROIAlign((2, 2), 1.0, 0)
    from_int = op(image(), torch.tensor([[0, 1, 1, 3, 3]]))
    assert from_int.dtype == torch.float32
    assert close(from_int, [[[[6.0, 7.0], [11.0, 12.0]]]])
    from_double = op(image(), torch.tensor([[0, 1, 1, 3, 3]], dtype=torch.float64))
    assert from_double.dtype == torch.float32
    assert close(from_double, [[[[6.0, 7.0], [11.0, 12.0]]]])
    double_input = op(image().double(), torch.tensor([[0, 1.0, 1, 3, 3]]))
    assert double_input.dtype == torch.float64
    assert close(double_input, [[[[6.0, 7.0], [11.0, 12.0]]]])


def test_roi_align_dequantizes_a_quantized_input():
    quantized = torch.quantize_per_tensor(image(), 1.0, 0, torch.quint8)
    out = ROIAlign((2, 2), 1.0, 0)(quantized, torch.tensor([[0, 1.0, 1, 3, 3]]))
    assert not out.is_quantized
    assert close(out, [[[[6.0, 7.0], [11.0, 12.0]]]])


def test_roi_align_no_rois():
    out = ROIAlign((2, 3), 1.0, 0)(image(), torch.zeros(0, 5))
    assert out.shape == (0, 1, 2, 3)


@pytest.mark.parametrize(
    "rois",
    [
        torch.tensor([[1.0, 1, 3, 3]]),
        torch.tensor([0, 1.0, 1, 3, 3]),
        torch.tensor([[0, 1.0, 1, 3, 3, 0]]),
    ],
)
def test_roi_align_refuses_rois_that_are_not_n_by_5(rois):
    op = ROIAlign((2, 2), 1.0, 0)
    with pytest.raises(AssertionError):
        op(image(), rois)


def test_roi_align_same_layer_called_twice():
    op = ROIAlign((2, 2), 1.0, 0)
    first = op(image(), torch.tensor([[0, 1.0, 1, 3, 3]]))
    second = op(image(), torch.tensor([[0, 0.0, 0, 2, 2]]))
    third = op(image(), torch.tensor([[0, 1.0, 1, 3, 3]]))
    assert close(first, [[[[6.0, 7.0], [11.0, 12.0]]]])
    assert close(second, [[[[0.0, 1.0], [5.0, 6.0]]]])
    assert torch.equal(first, third)


def test_roi_align_gradient_reaches_the_sampled_pixels():
    inp = image().requires_grad_(True)
    ROIAlign((2, 2), 1.0, 0)(inp, torch.tensor([[0, 1.0, 1, 3, 3]])).sum().backward()
    expected = torch.zeros(1, 1, 5, 5)
    expected[0, 0, 1:3, 1:3] = 1.0
    assert torch.allclose(inp.grad, expected, atol=1e-6)


def test_roi_align_empty_box_has_zero_output_and_gradient():
    inp = image().requires_grad_(True)
    out = ROIAlign((7, 7), 1.0, 0)(inp, torch.tensor([[0, 3.0, 4, 5, 4]]))
    assert out.shape == (1, 1, 7, 7)
    assert (out == 0).all()
    out.sum().backward()
    assert torch.allclose(inp.grad, torch.zeros_like(inp))


def test_roi_align_function_matches_the_layer():
    rois = torch.tensor([[0, 1.0, 1, 3, 3]])
    layer = ROIAlign((2, 2), 1.0, 0)(image(), rois)
    assert close(roi_align(image(), rois, (2, 2), 1.0, 0, True), [[[[6.0, 7.0], [11.0, 12.0]]]])
    assert torch.equal(roi_align(image(), rois, (2, 2), 1.0, 0, True), layer)
    assert torch.equal(roi_align_from_module(image(), rois, (2, 2), 1.0, 0, True), layer)


def test_roi_align_function_without_alignment_and_with_a_list_of_boxes():
    rois = torch.tensor([[0, 1.0, 1, 3, 3]])
    assert close(roi_align(image(), rois, (2, 2)), [[[[9.0, 10.0], [14.0, 15.0]]]])
    boxes = [torch.tensor([[1.0, 1, 3, 3]])]
    assert close(roi_align(image(), boxes, 2, 1.0, 0, True), [[[[6.0, 7.0], [11.0, 12.0]]]])


def test_roi_align_rotated_repr():
    assert (
        repr(ROIAlignRotated((7, 7), 0.25, 2))
        == "ROIAlignRotated(output_size=(7, 7), spatial_scale=0.25, sampling_ratio=2)"
    )
    assert (
        repr(ROIAlignRotatedFromModule(3, 1, 0))
        == "ROIAlignRotated(output_size=3, spatial_scale=1, sampling_ratio=0)"
    )


def test_roi_align_rotated_is_a_module_without_parameters():
    op = ROIAlignRotated((2, 2), 1.0, 0)
    assert isinstance(op, torch.nn.Module)
    assert list(op.parameters()) == []


def test_roi_align_rotated_right_angles():
    op = ROIAlignRotated((2, 2), 1.0, 0)
    inp = image()
    assert close(op(inp, torch.tensor([[0, 2.0, 2, 2, 2, 0]])), [[[[6.0, 7.0], [11.0, 12.0]]]])
    assert close(op(inp, torch.tensor([[0, 2.0, 2, 2, 2, 90]])), [[[[11.0, 6.0], [12.0, 7.0]]]])
    assert close(op(inp, torch.tensor([[0, 2.0, 2, 2, 2, 180]])), [[[[12.0, 11.0], [7.0, 6.0]]]])
    assert close(op(inp, torch.tensor([[0, 2.0, 2, 2, 2, 270]])), [[[[7.0, 12.0], [6.0, 11.0]]]])
    assert close(op(inp, torch.tensor([[0, 2.0, 2, 2, 2, -90]])), [[[[7.0, 12.0], [6.0, 11.0]]]])


def test_roi_align_rotated_45_degrees():
    out = ROIAlignRotated((2, 2), 1.0, 1)(image(), torch.tensor([[0, 2.5, 2.5, 2, 2, 45]]))
    expected = torch.tensor([[[[11.292893, 8.464466], [15.535534, 12.707107]]]])
    assert out.shape == (1, 1, 2, 2)
    assert torch.allclose(out, expected, atol=1e-4)


def test_roi_align_rotated_matches_roi_align_at_zero_degrees():
    rotated = ROIAlignRotated((3, 3), 1.0, 2)(image(), torch.tensor([[0, 2.0, 2.5, 3, 4, 0]]))
    plain = ROIAlign((3, 3), 1.0, 2)(image(), torch.tensor([[0, 0.5, 0.5, 3.5, 4.5]]))
    assert rotated.shape == (1, 1, 3, 3)
    assert torch.allclose(rotated, plain, atol=1e-5)


def test_roi_align_rotated_spatial_scale_and_rectangular_output():
    scaled = ROIAlignRotated((2, 2), 0.5, 0)(image(), torch.tensor([[0, 4.0, 4, 4, 4, 0]]))
    assert close(scaled, [[[[6.0, 7.0], [11.0, 12.0]]]])
    wide = ROIAlignRotated((1, 2), 1.0, 2)(image(), torch.tensor([[0, 2.0, 1, 4, 2, 0]]))
    assert close(wide, [[[[3.0, 5.0]]]])


def test_roi_align_rotated_batch_index_selects_the_image():
    two = torch.cat([image(), image() * 10])
    rois = torch.tensor([[1, 2.0, 2, 2, 2, 0], [0, 2.0, 2, 2, 2, 0]])
    out = ROIAlignRotated((2, 2), 1.0, 0)(two, rois)
    assert close(out, [[[[60.0, 70.0], [110.0, 120.0]]], [[[6.0, 7.0], [11.0, 12.0]]]])


def test_roi_align_rotated_keeps_the_dtype_of_the_input():
    op = ROIAlignRotated((2, 2), 1.0, 0)
    rois = torch.tensor([[0, 2.0, 2, 2, 2, 0]])
    half = op(image().half(), rois.half())
    assert half.dtype == torch.float16
    assert close(half, [[[[6.0, 7.0], [11.0, 12.0]]]])
    half_with_float_rois = op(image().half(), rois)
    assert half_with_float_rois.dtype == torch.float16
    assert close(half_with_float_rois, [[[[6.0, 7.0], [11.0, 12.0]]]])
    double = op(image().double(), rois.double())
    assert double.dtype == torch.float64
    assert close(double, [[[[6.0, 7.0], [11.0, 12.0]]]])


def test_roi_align_rotated_no_rois_and_empty_box():
    assert ROIAlignRotated((2, 3), 1.0, 0)(image(), torch.zeros(0, 6)).shape == (0, 1, 2, 3)
    empty_box = ROIAlignRotated((2, 2), 1.0, 0)(image(), torch.tensor([[0, 2.0, 2, 0, 0, 0]]))
    assert close(empty_box, [[[[0.0, 0.0], [0.0, 0.0]]]])


@pytest.mark.parametrize(
    "rois",
    [
        torch.tensor([[0, 2.0, 2, 2, 2]]),
        torch.tensor([0, 2.0, 2, 2, 2, 0]),
        torch.tensor([[0, 2.0, 2, 2, 2, 0, 0]]),
    ],
)
def test_roi_align_rotated_refuses_rois_that_are_not_n_by_6(rois):
    op = ROIAlignRotated((2, 2), 1.0, 0)
    with pytest.raises(AssertionError):
        op(image(), rois)


def test_roi_align_rotated_gradient_reaches_the_sampled_pixels():
    inp = image().requires_grad_(True)
    ROIAlignRotated((2, 2), 1.0, 0)(inp, torch.tensor([[0, 2.0, 2, 2, 2, 0]])).sum().backward()
    expected = torch.zeros(1, 1, 5, 5)
    expected[0, 0, 1:3, 1:3] = 1.0
    assert torch.allclose(inp.grad, expected, atol=1e-6)


def test_roi_align_rotated_function_matches_the_layer():
    rois = torch.tensor([[0, 2.0, 2, 2, 2, 90]])
    out = roi_align_rotated(image(), rois, (2, 2), 1.0, 0)
    assert close(out, [[[[11.0, 6.0], [12.0, 7.0]]]])
    assert torch.equal(out, ROIAlignRotated((2, 2), 1.0, 0)(image(), rois))
