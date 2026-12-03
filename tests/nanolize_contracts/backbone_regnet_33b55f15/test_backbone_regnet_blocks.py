# Tests of the RegNet stems and blocks against a reference written with torch.nn.functional.
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from detectron2.layers import CNNBlockBase
from detectron2.modeling.backbone.regnet import (
    ResBasicBlock,
    ResBottleneckBlock,
    ResStem,
    SimpleStem,
    VanillaBlock,
)


def pattern(shape):
    """A fixed tensor of the given shape: its values depend on the shape only."""
    count = 1
    for size in shape:
        count *= size
    values = torch.arange(count, dtype=torch.float32)
    return (torch.sin(values * 0.7 + len(shape)) * 0.3).reshape(tuple(shape))


def fill(module):
    """Give every parameter of the module the fixed tensor of its shape."""
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(pattern(parameter.shape))
    return module


def image(channels, size, batch=2):
    count = batch * channels * size * size
    values = torch.arange(count, dtype=torch.float32)
    return torch.cos(values * 0.37).reshape(batch, channels, size, size)


def parameter_shapes(module):
    return sorted(tuple(parameter.shape) for parameter in module.parameters())


class Affine(nn.Module):
    """A normalization without parameters: y = 0.5 * x + 0.25."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):
        assert x.shape[1] == self.channels
        return x * 0.5 + 0.25


def affine(x):
    return x * 0.5 + 0.25


def leaky():
    return nn.LeakyReLU(0.1)


def leaky_fn(x):
    return F.leaky_relu(x, 0.1)


ACTIVATIONS = [(nn.ReLU, F.relu), (leaky, leaky_fn), (nn.Tanh, torch.tanh)]


@pytest.mark.parametrize(
    "block_class", [ResStem, SimpleStem, VanillaBlock, ResBasicBlock, ResBottleneckBlock]
)
def test_block_classes_are_cnn_blocks(block_class):
    assert issubclass(block_class, CNNBlockBase)
    assert issubclass(block_class, nn.Module)


# ---------------------------------------------------------------- stems


def test_res_stem_attributes_and_parameters():
    stem = ResStem(3, 8, "BN", nn.ReLU)
    assert isinstance(stem, CNNBlockBase)
    assert (stem.in_channels, stem.out_channels, stem.stride) == (3, 8, 4)
    # a 7x7 convolution without bias, then the weight and the bias of the norm
    assert parameter_shapes(stem) == [(8,), (8,), (8, 3, 7, 7)]


def test_simple_stem_attributes_and_parameters():
    stem = SimpleStem(3, 8, "BN", nn.ReLU)
    assert isinstance(stem, CNNBlockBase)
    assert (stem.in_channels, stem.out_channels, stem.stride) == (3, 8, 2)
    assert parameter_shapes(stem) == [(8,), (8,), (8, 3, 3, 3)]


@pytest.mark.parametrize("activation_class, activation", ACTIVATIONS)
def test_res_stem_forward_matches_reference(activation_class, activation):
    stem = fill(ResStem(3, 4, Affine, activation_class))
    x = image(3, 16)
    out = stem(x)
    expected = F.conv2d(x, pattern((4, 3, 7, 7)), stride=2, padding=3)
    expected = activation(affine(expected))
    expected = F.max_pool2d(expected, 3, stride=2, padding=1)
    assert tuple(out.shape) == (2, 4, 4, 4)
    assert torch.allclose(out, expected, atol=1e-5)


@pytest.mark.parametrize("activation_class, activation", ACTIVATIONS)
def test_simple_stem_forward_matches_reference(activation_class, activation):
    stem = fill(SimpleStem(3, 4, Affine, activation_class))
    x = image(3, 16)
    out = stem(x)
    expected = activation(affine(F.conv2d(x, pattern((4, 3, 3, 3)), stride=2, padding=1)))
    assert tuple(out.shape) == (2, 4, 8, 8)
    assert torch.allclose(out, expected, atol=1e-5)


def test_stems_without_norm():
    # the empty string asks for no normalization layer: only the convolution has parameters
    x = image(3, 16)
    res = fill(ResStem(3, 4, "", nn.ReLU))
    assert parameter_shapes(res) == [(4, 3, 7, 7)]
    expected = F.relu(F.conv2d(x, pattern((4, 3, 7, 7)), stride=2, padding=3))
    expected = F.max_pool2d(expected, 3, stride=2, padding=1)
    assert torch.allclose(res(x), expected, atol=1e-5)

    simple = fill(SimpleStem(3, 4, "", nn.ReLU))
    assert parameter_shapes(simple) == [(4, 3, 3, 3)]
    expected = F.relu(F.conv2d(x, pattern((4, 3, 3, 3)), stride=2, padding=1))
    assert torch.allclose(simple(x), expected, atol=1e-5)


def test_stems_with_batch_norm_in_eval_mode():
    # a fresh BatchNorm in eval mode divides by sqrt(1 + eps), eps = 1e-5
    x = image(3, 16)
    scale = (1.0 + 1e-5) ** -0.5
    res = ResStem(3, 4, "BN", nn.ReLU).eval()
    simple = SimpleStem(3, 4, "BN", nn.ReLU).eval()
    with torch.no_grad():
        for stem in (res, simple):
            for parameter in stem.parameters():
                if parameter.dim() == 4:
                    parameter.copy_(pattern(parameter.shape))
        expected = F.relu(F.conv2d(x, pattern((4, 3, 7, 7)), stride=2, padding=3) * scale)
        expected = F.max_pool2d(expected, 3, stride=2, padding=1)
        assert torch.allclose(res(x), expected, atol=1e-5)
        expected = F.relu(F.conv2d(x, pattern((4, 3, 3, 3)), stride=2, padding=1) * scale)
        assert torch.allclose(simple(x), expected, atol=1e-5)


@pytest.mark.parametrize(
    "size, res_size, simple_size", [(1, 1, 1), (2, 1, 1), (7, 2, 4), (8, 2, 4), (9, 3, 5)]
)
def test_stem_output_sizes(size, res_size, simple_size):
    x = image(3, size, batch=1)
    assert tuple(ResStem(3, 2, "FrozenBN", nn.ReLU)(x).shape) == (1, 2, res_size, res_size)
    assert tuple(SimpleStem(3, 2, "FrozenBN", nn.ReLU)(x).shape) == (
        1,
        2,
        simple_size,
        simple_size,
    )


def test_stem_pinned_values():
    x = image(3, 8, batch=1)
    res = fill(ResStem(3, 2, Affine, nn.ReLU))(x)
    simple = fill(SimpleStem(3, 2, Affine, nn.ReLU))(x)
    assert tuple(res.shape) == (1, 2, 2, 2)
    assert tuple(simple.shape) == (1, 2, 4, 4)
    assert res.flatten().tolist() == pytest.approx(RES_STEM_VALUES, abs=1e-4)
    assert simple.flatten().tolist() == pytest.approx(SIMPLE_STEM_VALUES, abs=1e-4)


# ---------------------------------------------------------------- vanilla block


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("activation_class, activation", ACTIVATIONS)
def test_vanilla_block_forward_matches_reference(stride, activation_class, activation):
    block = fill(VanillaBlock(3, 5, stride, Affine, activation_class, None))
    assert (block.in_channels, block.out_channels, block.stride) == (3, 5, stride)
    assert parameter_shapes(block) == [(5, 3, 3, 3), (5, 5, 3, 3)]
    x = image(3, 8)
    out = block(x)
    expected = F.conv2d(x, pattern((5, 3, 3, 3)), stride=stride, padding=1)
    expected = activation(affine(expected))
    expected = F.conv2d(expected, pattern((5, 5, 3, 3)), stride=1, padding=1)
    expected = activation(affine(expected))
    assert tuple(out.shape) == (2, 5, 8 // stride, 8 // stride)
    assert torch.allclose(out, expected, atol=1e-5)


def test_vanilla_block_ignores_its_params_and_works_without_norm():
    x = image(3, 8)
    first = fill(VanillaBlock(3, 5, 1, "", nn.ReLU, None))
    second = fill(VanillaBlock(3, 5, 1, "", nn.ReLU, {"bot_mul": 0.25, "group_w": 1, "se_r": 0.5}))
    assert parameter_shapes(first) == [(5, 3, 3, 3), (5, 5, 3, 3)]
    assert parameter_shapes(second) == [(5, 3, 3, 3), (5, 5, 3, 3)]
    expected = F.relu(F.conv2d(x, pattern((5, 3, 3, 3)), padding=1))
    expected = F.relu(F.conv2d(expected, pattern((5, 5, 3, 3)), padding=1))
    assert torch.allclose(first(x), expected, atol=1e-5)
    assert torch.allclose(second(x), expected, atol=1e-5)


# ---------------------------------------------------------------- residual basic block


def basic_reference(x, w_in, w_out, stride, activation):
    f = F.conv2d(x, pattern((w_out, w_in, 3, 3)), stride=stride, padding=1)
    f = activation(affine(f))
    f = affine(F.conv2d(f, pattern((w_out, w_out, 3, 3)), stride=1, padding=1))
    if w_in != w_out or stride != 1:
        shortcut = affine(F.conv2d(x, pattern((w_out, w_in, 1, 1)), stride=stride))
    else:
        shortcut = x
    return activation(shortcut + f)


@pytest.mark.parametrize(
    "w_in, w_out, stride, shapes",
    [
        # same width and stride 1: the shortcut is the input itself
        (4, 4, 1, [(4, 4, 3, 3), (4, 4, 3, 3)]),
        # a stride alone asks for a projection
        (4, 4, 2, [(4, 4, 1, 1), (4, 4, 3, 3), (4, 4, 3, 3)]),
        # a change of width alone asks for a projection
        (3, 5, 1, [(5, 3, 1, 1), (5, 3, 3, 3), (5, 5, 3, 3)]),
        (3, 5, 2, [(5, 3, 1, 1), (5, 3, 3, 3), (5, 5, 3, 3)]),
    ],
)
@pytest.mark.parametrize("activation_class, activation", ACTIVATIONS)
def test_res_basic_block_forward_matches_reference(
    w_in, w_out, stride, shapes, activation_class, activation
):
    block = fill(ResBasicBlock(w_in, w_out, stride, Affine, activation_class, None))
    assert (block.in_channels, block.out_channels, block.stride) == (w_in, w_out, stride)
    assert parameter_shapes(block) == shapes
    x = image(w_in, 8)
    out = block(x)
    assert tuple(out.shape) == (2, w_out, 8 // stride, 8 // stride)
    assert torch.allclose(out, basic_reference(x, w_in, w_out, stride, activation), atol=1e-5)


def test_res_basic_block_identity_shortcut_with_zero_weights():
    # with all convolutions at zero and a frozen (identity) norm, f(x) is 0 and the block is relu(x)
    block = ResBasicBlock(4, 4, 1, "FrozenBN", nn.ReLU, None)
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.zero_()
    x = image(4, 6)
    assert torch.allclose(block(x), F.relu(x), atol=1e-6)


# ---------------------------------------------------------------- residual bottleneck block


def bottleneck_reference(x, w_in, w_out, stride, params, activation):
    w_b = int(round(w_out * params["bot_mul"]))
    w_se = int(round(w_in * params["se_r"]))
    groups = w_b // params["group_w"]
    f = activation(affine(F.conv2d(x, pattern((w_b, w_in, 1, 1)))))
    f = F.conv2d(f, pattern((w_b, w_b // groups, 3, 3)), stride=stride, padding=1, groups=groups)
    f = activation(affine(f))
    if w_se:
        squeezed = f.mean(dim=(2, 3), keepdim=True)
        excite = F.conv2d(squeezed, pattern((w_se, w_b, 1, 1)), pattern((w_se,)))
        excite = F.conv2d(activation(excite), pattern((w_b, w_se, 1, 1)), pattern((w_b,)))
        f = f * torch.sigmoid(excite)
    f = affine(F.conv2d(f, pattern((w_out, w_b, 1, 1))))
    if w_in != w_out or stride != 1:
        shortcut = affine(F.conv2d(x, pattern((w_out, w_in, 1, 1)), stride=stride))
    else:
        shortcut = x
    return activation(shortcut + f)


BOTTLENECK_CASES = [
    # w_in, w_out, stride, params, parameter shapes
    (
        8,
        8,
        1,
        {"bot_mul": 1.0, "group_w": 8, "se_r": 0.0},
        [(8, 8, 1, 1), (8, 8, 1, 1), (8, 8, 3, 3)],
    ),
    (
        8,
        8,
        2,
        {"bot_mul": 1.0, "group_w": 2, "se_r": 0.0},
        [(8, 2, 3, 3), (8, 8, 1, 1), (8, 8, 1, 1), (8, 8, 1, 1)],
    ),
    (
        4,
        8,
        1,
        {"bot_mul": 0.5, "group_w": 2, "se_r": 0.0},
        [(4, 2, 3, 3), (4, 4, 1, 1), (8, 4, 1, 1), (8, 4, 1, 1)],
    ),
    (
        6,
        12,
        2,
        {"bot_mul": 0.5, "group_w": 3, "se_r": 0.0},
        [(6, 3, 3, 3), (6, 6, 1, 1), (12, 6, 1, 1), (12, 6, 1, 1)],
    ),
    # squeeze and excitation: two 1x1 convolutions with bias, 8 * 0.25 = 2 channels wide
    (
        8,
        8,
        1,
        {"bot_mul": 1.0, "group_w": 4, "se_r": 0.25},
        [(2,), (2, 8, 1, 1), (8,), (8, 2, 1, 1), (8, 4, 3, 3), (8, 8, 1, 1), (8, 8, 1, 1)],
    ),
    # the squeeze width follows the input width of the block: 4 * 0.25 = 1
    (
        4,
        12,
        2,
        {"bot_mul": 0.5, "group_w": 1, "se_r": 0.25},
        [
            (1,),
            (1, 6, 1, 1),
            (6,),
            (6, 1, 1, 1),
            (6, 1, 3, 3),
            (6, 4, 1, 1),
            (12, 4, 1, 1),
            (12, 6, 1, 1),
        ],
    ),
    # a bottleneck wider than the block: 4 * 2.0 = 8 channels
    (
        4,
        4,
        1,
        {"bot_mul": 2.0, "group_w": 4, "se_r": 0.0},
        [(4, 8, 1, 1), (8, 4, 1, 1), (8, 4, 3, 3)],
    ),
]


@pytest.mark.parametrize("w_in, w_out, stride, params, shapes", BOTTLENECK_CASES)
@pytest.mark.parametrize("activation_class, activation", ACTIVATIONS)
def test_res_bottleneck_block_forward_matches_reference(
    w_in, w_out, stride, params, shapes, activation_class, activation
):
    block = fill(ResBottleneckBlock(w_in, w_out, stride, Affine, activation_class, dict(params)))
    assert isinstance(block, CNNBlockBase)
    assert (block.in_channels, block.out_channels, block.stride) == (w_in, w_out, stride)
    assert parameter_shapes(block) == shapes
    x = image(w_in, 8)
    out = block(x)
    expected = bottleneck_reference(x, w_in, w_out, stride, params, activation)
    assert tuple(out.shape) == (2, w_out, 8 // stride, 8 // stride)
    assert torch.allclose(out, expected, atol=1e-5)


@pytest.mark.parametrize(
    "se_ratio, has_se",
    # the squeeze width is int(round(8 * se_ratio)): no squeeze and excitation when that is 0
    [(0.0, False), (0.05, False), (0.07, True), (0.125, True)],
)
def test_res_bottleneck_block_se_only_when_its_width_rounds_above_zero(se_ratio, has_se):
    params = {"bot_mul": 1.0, "group_w": 8, "se_r": se_ratio}
    block = ResBottleneckBlock(8, 8, 1, "FrozenBN", nn.ReLU, params)
    biases = [tuple(p.shape) for p in block.parameters() if p.dim() == 1]
    assert sorted(biases) == ([(1,), (8,)] if has_se else [])


def test_res_blocks_with_batch_norm_in_train_and_eval_mode():
    # in train mode the norm uses the statistics of the batch, in eval mode its running ones
    x = image(4, 8)
    params = {"bot_mul": 1.0, "group_w": 2, "se_r": 0.0}
    for block in (
        ResBasicBlock(4, 6, 2, "BN", nn.ReLU, None),
        ResBottleneckBlock(4, 6, 2, "BN", nn.ReLU, params),
        VanillaBlock(4, 6, 2, "BN", nn.ReLU, None),
    ):
        buffers_before = {k: v.clone() for k, v in block.named_buffers()}
        block.eval()
        with torch.no_grad():
            eval_out = block(x)
        assert all(torch.equal(v, buffers_before[k]) for k, v in block.named_buffers())
        block.train()
        with torch.no_grad():
            train_out = block(x)
        assert tuple(train_out.shape) == tuple(eval_out.shape) == (2, 6, 4, 4)
        assert not torch.allclose(train_out, eval_out, atol=1e-6)
        changed = [k for k, v in block.named_buffers() if not torch.equal(v, buffers_before[k])]
        assert len(changed) > 0


def test_block_pinned_values():
    x = image(4, 4, batch=1)
    vanilla = fill(VanillaBlock(4, 2, 2, Affine, nn.ReLU, None))(x)
    basic = fill(ResBasicBlock(4, 2, 2, Affine, nn.ReLU, None))(x)
    params = {"bot_mul": 2.0, "group_w": 2, "se_r": 0.5}
    bottleneck = fill(ResBottleneckBlock(4, 2, 2, Affine, nn.ReLU, params))(x)
    for out in (vanilla, basic, bottleneck):
        assert tuple(out.shape) == (1, 2, 2, 2)
    assert vanilla.flatten().tolist() == pytest.approx(VANILLA_VALUES, abs=1e-4)
    assert basic.flatten().tolist() == pytest.approx(BASIC_VALUES, abs=1e-4)
    assert bottleneck.flatten().tolist() == pytest.approx(BOTTLENECK_VALUES, abs=1e-4)


RES_STEM_VALUES = [0.381784, 0.411002, 0.430302, 0.434828, 0.332991, 0.34968, 0.329442, 0.41782]
SIMPLE_STEM_VALUES = [
    0.344706, 0.378258, 0.270684, 0.152291, 0.30344, 0.688668, 0.770795, 0.580515,
    0.110276, 0.556339, 0.765315, 0.704747, 0.0, 0.384047, 0.692605, 0.769654,
    0.349493, 0.405298, 0.309872, 0.18313, 0.296815, 0.700482, 0.805191, 0.619502,
    0.096664, 0.553858, 0.790309, 0.744144, 0.0, 0.367593, 0.704937, 0.804321,
]  # fmt: skip
VANILLA_VALUES = [0.724678, 0.353506, 0.0, 0.0, 0.737955, 0.37409, 0.0, 0.0]
BASIC_VALUES = [0.621648, 0.238634, 0.23191, 0.299045, 1.333874, 1.021357, 0.0, 0.0]
BOTTLENECK_VALUES = [0.056277, 0.029161, 0.759776, 0.825957, 0.941206, 1.009476, 0.26143, 0.154617]
