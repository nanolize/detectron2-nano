# Tests of RegNet: the stages it derives from its parameters, and what it shares with AnyNet.
import pytest
import torch
from torch import nn

from detectron2.layers import CNNBlockBase, ShapeSpec
from detectron2.modeling.backbone import Backbone, RegNet
from detectron2.modeling.backbone import regnet as regnet_module
from detectron2.modeling.backbone.regnet import AnyNet, ResBottleneckBlock, SimpleStem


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


class Affine(nn.Module):
    """A normalization without parameters: y = 0.5 * x + 0.25."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):
        assert x.shape[1] == self.channels
        return x * 0.5 + 0.25


class PlainBlock(CNNBlockBase):
    """A block of the test: one 1x1 convolution."""

    def __init__(self, w_in, w_out, stride):
        super().__init__(w_in, w_out, stride)
        self.conv = nn.Conv2d(w_in, w_out, 1, stride=stride, bias=False)

    def forward(self, x):
        return self.conv(x)


def recorders():
    """A stem class and a block class that note the arguments they are called with."""
    stem_calls, block_calls = [], []

    def stem_class(w_in, w_out, norm, activation_class):
        stem_calls.append((w_in, w_out, norm, activation_class))
        return PlainBlock(w_in, w_out, 2)

    def block_class(w_in, w_out, stride, norm, activation_class, params):
        block_calls.append((w_in, w_out, stride, norm, activation_class, dict(params)))
        return PlainBlock(w_in, w_out, stride)

    return stem_class, block_class, stem_calls, block_calls


def build(**kwargs):
    """Build a RegNet of recording blocks; return it with the block calls, without activation."""
    stem_class, block_class, stem_calls, block_calls = recorders()
    model = RegNet(stem_class=stem_class, stem_width=32, block_class=block_class, **kwargs)
    calls = [(c[0], c[1], c[2], c[3], c[5]) for c in block_calls]
    return model, stem_calls, block_calls, calls


def expected_calls(stages, stem_width=32, stride=2, norm="BN", bot_mul=1.0, se_r=0.0):
    """The block calls of stages given as (width, depth, group width)."""
    calls = []
    w_in = stem_width
    for width, depth, group_w in stages:
        params = {"bot_mul": bot_mul, "group_w": group_w, "se_r": se_r}
        for index in range(depth):
            calls.append((w_in, width, stride if index == 0 else 1, norm, params))
            w_in = width
    return calls


def test_regnet_classes():
    assert issubclass(RegNet, AnyNet)
    assert issubclass(RegNet, Backbone)
    assert issubclass(regnet_module.RegNet, regnet_module.AnyNet)
    model, stem_calls, block_calls, calls = build(depth=1, w_a=10.0, w_0=8, w_m=2.0, group_width=4)
    assert isinstance(model, regnet_module.RegNet)
    assert isinstance(model, AnyNet)


REGNET_CASES = [
    # RegNetX-400MF
    (
        dict(depth=22, w_a=24.48, w_0=24, w_m=2.54, group_width=16),
        [(32, 1, 16), (64, 2, 16), (160, 7, 16), (384, 12, 16)],
    ),
    # RegNetX-4GF
    (
        dict(depth=23, w_a=38.65, w_0=96, w_m=2.43, group_width=40),
        [(80, 2, 40), (240, 5, 40), (560, 14, 40), (1360, 2, 40)],
    ),
    # RegNetX-200MF
    (
        dict(depth=13, w_a=36.44, w_0=24, w_m=2.49, group_width=8),
        [(24, 1, 8), (56, 1, 8), (152, 4, 8), (368, 7, 8)],
    ),
    # the smallest depth: one block, one stage
    (dict(depth=1, w_a=10.0, w_0=8, w_m=2.0, group_width=4), [(8, 1, 4)]),
    # no growth of the width: one stage
    (dict(depth=3, w_a=0, w_0=16, w_m=2.0, group_width=4), [(16, 3, 4)]),
    (dict(depth=4, w_a=8.0, w_0=8, w_m=2.0, group_width=4), [(8, 1, 4), (16, 1, 4), (32, 2, 4)]),
    (
        dict(depth=6, w_a=8.0, w_0=8, w_m=1.5, group_width=8),
        [(8, 1, 8), (16, 1, 8), (24, 2, 8), (40, 2, 8)],
    ),
    # widths are made multiples of the group width
    (
        dict(depth=6, w_a=8.0, w_0=8, w_m=2.0, group_width=6),
        [(6, 1, 6), (18, 1, 6), (30, 3, 6), (66, 1, 6)],
    ),
    # a group width above the width of a stage is cut down to that width
    (
        dict(depth=6, w_a=8.0, w_0=8, w_m=2.0, group_width=100),
        [(8, 1, 8), (16, 1, 16), (32, 3, 32), (64, 1, 64)],
    ),
]


@pytest.mark.parametrize("kwargs, stages", REGNET_CASES)
def test_regnet_stages_from_parameters(kwargs, stages):
    model, stem_calls, block_calls, calls = build(**kwargs)
    assert len(stem_calls) == 1
    assert stem_calls[0][:3] == (3, 32, "BN")
    assert calls == expected_calls(stages)
    names = ["s{}".format(index + 1) for index in range(len(stages))]
    assert [name for name, child in model.named_children()] == ["stem"] + names
    # by default the last stage is the output
    last = len(stages)
    assert model.output_shape() == {
        names[-1]: ShapeSpec(channels=stages[-1][0], stride=2 ** (last + 1))
    }


@pytest.mark.parametrize(
    "bottleneck_ratio, stages",
    [
        (0.5, [(8, 1, 4), (12, 1, 6), (36, 3, 6), (60, 1, 6)]),
        (2, [(9, 1, 6), (15, 1, 6), (33, 3, 6), (63, 1, 6)]),
    ],
)
def test_regnet_bottleneck_ratio_adjusts_widths_and_groups(bottleneck_ratio, stages):
    model, stem_calls, block_calls, calls = build(
        depth=6, w_a=8.0, w_0=8, w_m=2.0, group_width=6, bottleneck_ratio=bottleneck_ratio
    )
    assert calls == expected_calls(stages, bot_mul=bottleneck_ratio)
    assert model.output_shape() == {"s4": ShapeSpec(channels=stages[-1][0], stride=32)}


def test_regnet_bottleneck_ratio_quarter_with_odd_group_width():
    model, stem_calls, block_calls, calls = build(
        depth=6, w_a=8.0, w_0=8, w_m=2.0, group_width=5, bottleneck_ratio=0.25
    )
    stages = [(8, 1, 2), (16, 1, 4), (40, 3, 5), (60, 1, 5)]
    assert calls == expected_calls(stages, bot_mul=0.25)


def test_regnet_passes_se_ratio_norm_and_stride_on():
    # RegNetY-4GF with a stride of 1 in every stage
    model, stem_calls, block_calls, calls = build(
        depth=22,
        w_a=31.41,
        w_0=96,
        w_m=2.24,
        group_width=64,
        se_ratio=0.25,
        stride=1,
        norm="FrozenBN",
        activation_class=nn.Tanh,
        out_features=["stem", "s1", "s2", "s3", "s4"],
    )
    stages = [(128, 2, 64), (192, 6, 64), (512, 12, 64), (1088, 2, 64)]
    assert stem_calls == [(3, 32, "FrozenBN", nn.Tanh)]
    assert calls == expected_calls(stages, stride=1, norm="FrozenBN", se_r=0.25)
    assert [call[4] for call in block_calls] == [nn.Tanh] * 22
    assert model.output_shape() == {
        "stem": ShapeSpec(channels=32, stride=2),
        "s1": ShapeSpec(channels=128, stride=2),
        "s2": ShapeSpec(channels=192, stride=2),
        "s3": ShapeSpec(channels=512, stride=2),
        "s4": ShapeSpec(channels=1088, stride=2),
    }


def test_regnet_widths_and_group_widths_are_python_ints():
    model, stem_calls, block_calls, calls = build(depth=6, w_a=8.0, w_0=8, w_m=2.0, group_width=6)
    for w_in, w_out, stride, norm, params in calls:
        assert isinstance(w_in, int)
        assert isinstance(w_out, int)
        assert isinstance(stride, int)
        assert isinstance(params["group_w"], int)
    spec = model.output_shape()["s4"]
    assert isinstance(spec.channels, int)
    assert isinstance(spec.stride, int)


def test_regnet_default_activation_is_inplace_relu():
    model, stem_calls, block_calls, calls = build(depth=4, w_a=8.0, w_0=8, w_m=2.0, group_width=4)
    factories = [stem_calls[0][3]] + [call[4] for call in block_calls]
    assert len(factories) == 5
    for factory in factories:
        activation = factory()
        assert isinstance(activation, nn.ReLU)
        assert activation.inplace is True
        assert activation(torch.tensor([-1.0, 0.0, 2.0])).tolist() == [0.0, 0.0, 2.0]


@pytest.mark.parametrize(
    "kwargs",
    [
        # w_0 must be a multiple of 8
        dict(depth=4, w_a=8.0, w_0=12, w_m=2.0, group_width=4),
        # w_0 must be above 0
        dict(depth=4, w_a=8.0, w_0=0, w_m=2.0, group_width=4),
        # w_m must be above 1
        dict(depth=4, w_a=8.0, w_0=8, w_m=1.0, group_width=4),
        # w_a must not be negative
        dict(depth=4, w_a=-1.0, w_0=8, w_m=2.0, group_width=4),
        # the group width and the bottleneck ratio must be above 0
        dict(depth=4, w_a=8.0, w_0=8, w_m=2.0, group_width=0),
        dict(depth=4, w_a=8.0, w_0=8, w_m=2.0, group_width=4, bottleneck_ratio=0),
    ],
)
def test_regnet_rejects_parameters(kwargs):
    stem_class, block_class, stem_calls, block_calls = recorders()
    with pytest.raises(AssertionError):
        RegNet(stem_class=stem_class, stem_width=32, block_class=block_class, **kwargs)


def test_regnet_rejects_unknown_out_feature():
    stem_class, block_class, stem_calls, block_calls = recorders()
    with pytest.raises(
        AssertionError, match="Available children: stem, s1, s2, s3 does not include s4"
    ):
        RegNet(
            stem_class=stem_class,
            stem_width=32,
            block_class=block_class,
            depth=4,
            w_a=8.0,
            w_0=8,
            w_m=2.0,
            group_width=4,
            out_features=["s4"],
        )


def tiny_regnet(**overrides):
    kwargs = dict(
        stem_class=SimpleStem,
        stem_width=4,
        block_class=ResBottleneckBlock,
        depth=4,
        w_a=8.0,
        w_0=8,
        w_m=2.0,
        group_width=4,
        se_ratio=0.25,
        norm=Affine,
        out_features=["stem", "s1", "s2", "s3"],
    )
    kwargs.update(overrides)
    return RegNet(**kwargs)


def test_regnet_forward_equals_anynet_with_the_derived_stages():
    model = fill(tiny_regnet())
    reference = AnyNet(
        stem_class=SimpleStem,
        stem_width=4,
        block_class=ResBottleneckBlock,
        depths=[1, 1, 2],
        widths=[8, 16, 32],
        group_widths=[4, 4, 4],
        strides=[2, 2, 2],
        bottleneck_ratios=[1.0, 1.0, 1.0],
        se_ratio=0.25,
        activation_class=nn.ReLU,
        norm=Affine,
        out_features=["stem", "s1", "s2", "s3"],
    )
    fill(reference)
    assert model.output_shape() == reference.output_shape()
    assert model.output_shape() == {
        "stem": ShapeSpec(channels=4, stride=2),
        "s1": ShapeSpec(channels=8, stride=4),
        "s2": ShapeSpec(channels=16, stride=8),
        "s3": ShapeSpec(channels=32, stride=16),
    }
    x = image(3, 32)
    out = model(x)
    expected = reference(x)
    assert {name: tuple(value.shape) for name, value in out.items()} == {
        "stem": (2, 4, 16, 16),
        "s1": (2, 8, 8, 8),
        "s2": (2, 16, 4, 4),
        "s3": (2, 32, 2, 2),
    }
    for name in expected:
        assert torch.allclose(out[name], expected[name], atol=1e-5)


def test_regnet_forward_pinned_values():
    model = fill(tiny_regnet(out_features=["s3"]))
    out = model(image(3, 16, batch=1))
    assert list(out) == ["s3"]
    assert tuple(out["s3"].shape) == (1, 32, 1, 1)
    assert out["s3"].flatten().tolist() == pytest.approx(TINY_S3_VALUES, abs=1e-4)


def test_regnet_freeze_at_and_freeze():
    model = tiny_regnet(norm="BN", freeze_at=2)
    children = dict(model.named_children())
    frozen = {
        name: [parameter.requires_grad for parameter in child.parameters()]
        for name, child in children.items()
    }
    assert not any(frozen["stem"]) and not any(frozen["s1"])
    assert all(frozen["s2"]) and all(frozen["s3"])
    assert len(frozen["stem"]) > 0 and len(frozen["s1"]) > 0 and len(frozen["s2"]) > 0
    returned = model.freeze(4)
    assert isinstance(returned, RegNet)
    assert not any(parameter.requires_grad for parameter in model.parameters())
    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    with pytest.raises(AssertionError, match=r"Model takes an input of shape \(N, C, H, W\)"):
        model(torch.zeros(3, 8, 8))


TINY_S3_VALUES = [
    0.5509, 0.860864, 0.677045, 0.780896, 0.838057, 0.578782, 0.912992, 0.575181,
    0.95194, 0.619058, 0.770569, 0.77114, 0.67917, 0.926243, 0.536225, 0.914433,
    0.602223, 0.884119, 0.722548, 0.667689, 0.858186, 0.603794, 0.968272, 0.549227,
    0.863784, 0.673598, 0.785061, 0.83393, 0.581461, 0.911839, 0.575202, 0.953655,
]  # fmt: skip
