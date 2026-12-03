# DeformConv and ModulatedDeformConv with tensors on the CPU.
import pytest
import torch
from torch.nn import functional as F

from detectron2.layers import DeformConv, ModulatedDeformConv

CPU = torch.device("cpu")


def image():
    return torch.arange(25, dtype=torch.float32, device=CPU).reshape(1, 1, 5, 5)


def ones_conv(*args, **kwargs):
    conv = DeformConv(*args, **kwargs).to(CPU)
    torch.nn.init.ones_(conv.weight)
    return conv


def close(output, expected):
    expected = torch.tensor(expected, dtype=output.dtype)
    return output.shape == expected.shape and torch.allclose(output, expected, atol=1e-4)


def test_deform_conv_parameters():
    conv = DeformConv(4, 6, (3, 5), stride=2, padding=(1, 2), groups=2)
    assert isinstance(conv, torch.nn.Module)
    assert conv.weight.shape == (6, 2, 3, 5)
    assert conv.weight.requires_grad
    assert conv.bias is None
    assert sorted(name for name, p in conv.named_parameters()) == ["weight"]


def test_deform_conv_extra_repr():
    conv = DeformConv(
        4, 6, (3, 5), stride=2, padding=(1, 2), dilation=3, groups=2, deformable_groups=4
    )
    assert conv.extra_repr() == (
        "in_channels=4, out_channels=6, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2), "
        "dilation=(3, 3), groups=2, deformable_groups=4, bias=False"
    )
    assert repr(DeformConv(1, 1, 1)) == (
        "DeformConv(in_channels=1, out_channels=1, kernel_size=(1, 1), stride=(1, 1), "
        "padding=(0, 0), dilation=(1, 1), groups=1, deformable_groups=1, bias=False)"
    )


def test_deform_conv_refuses_a_bias():
    with pytest.raises(AssertionError):
        DeformConv(1, 1, 3, bias=True)


def test_deform_conv_refuses_channels_not_divisible_by_groups():
    with pytest.raises(AssertionError, match="in_channels 3 cannot be divisible by groups 2"):
        DeformConv(3, 4, 3, groups=2)
    with pytest.raises(AssertionError, match="out_channels 3 cannot be divisible by groups 2"):
        DeformConv(4, 3, 3, groups=2)


def test_deform_conv_zero_offset_is_a_convolution():
    out = ones_conv(1, 1, 3)(image(), torch.zeros(1, 18, 3, 3))
    assert close(out, [[[[54.0, 63, 72], [99, 108, 117], [144, 153, 162]]]])
    assert torch.allclose(out, F.conv2d(image(), torch.ones(1, 1, 3, 3)), atol=1e-4)


def test_deform_conv_zero_offset_with_padding():
    out = ones_conv(1, 1, 3, padding=1)(image(), torch.zeros(1, 18, 5, 5))
    assert close(
        out,
        [
            [
                [
                    [12.0, 21, 27, 33, 24],
                    [33, 54, 63, 72, 51],
                    [63, 99, 108, 117, 81],
                    [93, 144, 153, 162, 111],
                    [72, 111, 117, 123, 84],
                ]
            ]
        ],
    )


def test_deform_conv_stride_and_dilation():
    strided = ones_conv(1, 1, 3, stride=2, padding=1)(image(), torch.zeros(1, 18, 3, 3))
    assert close(strided, [[[[12.0, 27, 24], [63, 108, 81], [72, 117, 84]]]])
    dilated = ones_conv(1, 1, 3, dilation=2)(image(), torch.zeros(1, 18, 1, 1))
    assert close(dilated, [[[[108.0]]]])


def test_deform_conv_offset_channels_are_y_then_x():
    conv = ones_conv(1, 1, 1)
    zeros, ones = torch.zeros(1, 5, 5), torch.ones(1, 5, 5)
    shifted_x = conv(image(), torch.stack([zeros, ones], dim=1))
    assert close(
        shifted_x,
        [
            [
                [
                    [1.0, 2, 3, 4, 0],
                    [6, 7, 8, 9, 0],
                    [11, 12, 13, 14, 0],
                    [16, 17, 18, 19, 0],
                    [21, 22, 23, 24, 0],
                ]
            ]
        ],
    )
    shifted_y = conv(image(), torch.stack([ones, zeros], dim=1))
    assert close(
        shifted_y,
        [
            [
                [
                    [5.0, 6, 7, 8, 9],
                    [10, 11, 12, 13, 14],
                    [15, 16, 17, 18, 19],
                    [20, 21, 22, 23, 24],
                    [0, 0, 0, 0, 0],
                ]
            ]
        ],
    )


def test_deform_conv_fractional_offset_interpolates():
    out = ones_conv(1, 1, 1)(image(), torch.full((1, 2, 5, 5), 0.5))
    assert close(
        out,
        [
            [
                [
                    [3.0, 4, 5, 6, 3.25],
                    [8, 9, 10, 11, 5.75],
                    [13, 14, 15, 16, 8.25],
                    [18, 19, 20, 21, 10.75],
                    [10.25, 10.75, 11.25, 11.75, 6.0],
                ]
            ]
        ],
    )


def test_deform_conv_channels_groups_and_batch():
    two_channels = torch.stack([torch.ones(5, 5), 2 * torch.ones(5, 5)])[None]
    offset = torch.zeros(1, 18, 3, 3)
    summed = ones_conv(2, 3, 3)(two_channels, offset)
    assert summed.shape == (1, 3, 3, 3)
    assert torch.allclose(summed, torch.full((1, 3, 3, 3), 27.0))
    grouped = ones_conv(2, 2, 3, groups=2)(two_channels, offset)
    assert grouped.shape == (1, 2, 3, 3)
    assert torch.allclose(grouped[0, 0], torch.full((3, 3), 9.0))
    assert torch.allclose(grouped[0, 1], torch.full((3, 3), 18.0))
    batch = ones_conv(1, 1, 3)(torch.cat([image(), image() * 2]), torch.zeros(2, 18, 3, 3))
    assert batch.shape == (2, 1, 3, 3)
    assert torch.allclose(batch[1], 2 * batch[0])
    assert torch.allclose(batch[:, 0, 0, 0], torch.tensor([54.0, 108.0]))


def test_deform_conv_norm_then_activation():
    offset = torch.zeros(1, 18, 3, 3)
    normed = ones_conv(1, 1, 3, norm=lambda x: x - 100)(image(), offset)
    assert close(normed, [[[[-46.0, -37, -28], [-1, 8, 17], [44, 53, 62]]]])
    both = ones_conv(1, 1, 3, norm=lambda x: x - 100, activation=torch.relu)(image(), offset)
    assert close(both, [[[[0.0, 0, 0], [0, 8, 17], [44, 53, 62]]]])
    ordered = ones_conv(1, 1, 3, norm=lambda x: x * 2, activation=lambda x: x + 1)(image(), offset)
    assert close(ordered, [[[[109.0, 127, 145], [199, 217, 235], [289, 307, 325]]]])


def test_deform_conv_input_smaller_than_kernel():
    padded = ones_conv(1, 1, 3, padding=1)(torch.ones(1, 1, 2, 2), torch.zeros(1, 18, 2, 2))
    assert close(padded, [[[[4.0, 4.0], [4.0, 4.0]]]])
    five = ones_conv(1, 1, 5, padding=2)(torch.ones(1, 1, 4, 4), torch.zeros(1, 50, 4, 4))
    assert five.shape == (1, 1, 4, 4)
    assert close(five, [[[[9.0, 12, 12, 9], [12, 16, 16, 12], [12, 16, 16, 12], [9, 12, 12, 9]]]])


def test_deform_conv_refuses_an_input_without_output():
    conv = ones_conv(1, 1, 3)
    with pytest.raises(ValueError, match=r"convolution input is too small \(output would be 1x1x0x0\)"):
        conv(torch.ones(1, 1, 2, 2), torch.zeros(1, 18, 2, 2))


def test_deform_conv_refuses_an_input_that_is_not_4d():
    conv = ones_conv(1, 1, 3, padding=1)
    with pytest.raises(ValueError, match="Expected 4D tensor as input, got 3D tensor instead."):
        conv(image()[0], torch.zeros(18, 5, 5))


def test_deform_conv_refuses_wrong_offset_channels():
    conv = ones_conv(1, 1, 3, padding=1)
    with pytest.raises(RuntimeError):
        conv(torch.ones(1, 1, 3, 3), torch.zeros(1, 9, 3, 3))
    # the layer still works after the refusal
    out = conv(torch.ones(1, 1, 3, 3), torch.zeros(1, 18, 3, 3))
    assert close(out, [[[[4.0, 6, 4], [6, 9, 6], [4, 6, 4]]]])


def test_deform_conv_deformable_groups_on_cpu_tensors():
    conv = ones_conv(2, 2, 3, padding=1, deformable_groups=2)
    with pytest.raises(
        NotImplementedError,
        match="Deformable Conv with deformable_groups != 1 is not supported on CPUs!",
    ):
        conv(torch.ones(1, 2, 5, 5, device=CPU), torch.zeros(1, 36, 5, 5, device=CPU))


def test_deform_conv_empty_input_gives_an_empty_output_of_the_right_shape():
    same = ones_conv(3, 4, 3, padding=1)(torch.zeros(0, 3, 5, 5), torch.zeros(0, 18, 5, 5))
    assert same.shape == (0, 4, 5, 5)
    assert same.dtype == torch.float32
    strided = ones_conv(3, 4, 3, stride=2)(torch.zeros(0, 3, 7, 9), torch.zeros(0, 18, 3, 4))
    assert strided.shape == (0, 4, 3, 4)


def test_deform_conv_double_precision():
    conv = ones_conv(1, 1, 3).double()
    out = conv(image().double(), torch.zeros(1, 18, 3, 3, dtype=torch.float64))
    assert out.dtype == torch.float64
    assert close(out, [[[[54.0, 63, 72], [99, 108, 117], [144, 153, 162]]]])


def test_modulated_deform_conv_parameters():
    conv = ModulatedDeformConv(4, 6, (3, 5), stride=2, padding=1, groups=2)
    assert isinstance(conv, torch.nn.Module)
    assert conv.weight.shape == (6, 2, 3, 5)
    assert conv.bias.shape == (6,)
    assert conv.bias.tolist() == [0.0] * 6
    assert sorted(name for name, p in conv.named_parameters()) == ["bias", "weight"]
    without = ModulatedDeformConv(4, 6, 3, bias=False)
    assert without.bias is None
    assert sorted(name for name, p in without.named_parameters()) == ["weight"]


def test_modulated_deform_conv_extra_repr():
    conv = ModulatedDeformConv(
        4, 6, (3, 5), stride=2, padding=1, dilation=3, groups=2, deformable_groups=4, bias=False
    )
    assert conv.extra_repr() == (
        "in_channels=4, out_channels=6, kernel_size=(3, 5), stride=2, padding=1, "
        "dilation=3, groups=2, deformable_groups=4, bias=False"
    )
    assert ModulatedDeformConv(4, 6, 3).extra_repr() == (
        "in_channels=4, out_channels=6, kernel_size=(3, 3), stride=1, padding=0, "
        "dilation=1, groups=1, deformable_groups=1, bias=True"
    )
    assert repr(ModulatedDeformConv(1, 1, 1)) == (
        "ModulatedDeformConv(in_channels=1, out_channels=1, kernel_size=(1, 1), stride=1, "
        "padding=0, dilation=1, groups=1, deformable_groups=1, bias=True)"
    )


def test_modulated_deform_conv_refuses_cpu_tensors():
    conv = ModulatedDeformConv(1, 1, 3, padding=1).to(CPU)
    inputs = image()
    offset = torch.zeros(1, 18, 5, 5, device=CPU)
    mask = torch.ones(1, 9, 5, 5, device=CPU)
    with pytest.raises(NotImplementedError, match="Deformable Conv is not supported on CPUs!"):
        conv(inputs, offset, mask)
