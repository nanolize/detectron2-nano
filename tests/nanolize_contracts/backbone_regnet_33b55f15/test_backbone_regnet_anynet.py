# Tests of AnyNet: how it builds its stem and stages, forward, output_shape and freeze.
import pytest
import torch
from torch import nn

from detectron2.layers import CNNBlockBase, FrozenBatchNorm2d, ShapeSpec
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.backbone.regnet import (
    AnyNet,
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


def recorders(stem_stride=2):
    """A stem class and a block class that note the arguments they are called with."""
    stem_calls, block_calls = [], []

    def stem_class(w_in, w_out, norm, activation_class):
        stem_calls.append((w_in, w_out, norm, activation_class))
        return PlainBlock(w_in, w_out, stem_stride)

    def block_class(w_in, w_out, stride, norm, activation_class, params):
        block_calls.append((w_in, w_out, stride, norm, activation_class, dict(params)))
        return PlainBlock(w_in, w_out, stride)

    return stem_class, block_class, stem_calls, block_calls


def small_anynet(**overrides):
    kwargs = dict(
        stem_class=SimpleStem,
        stem_width=4,
        block_class=ResBasicBlock,
        depths=[2, 1],
        widths=[4, 8],
        group_widths=[1, 1],
        strides=[1, 2],
        bottleneck_ratios=[1.0, 1.0],
        se_ratio=0.0,
        activation_class=nn.ReLU,
    )
    kwargs.update(overrides)
    return AnyNet(**kwargs)


def test_anynet_is_a_backbone():
    assert issubclass(AnyNet, Backbone)
    model = small_anynet()
    assert isinstance(model, Backbone)
    assert isinstance(model, nn.Module)


# ---------------------------------------------------------------- construction


def test_anynet_calls_stem_class_and_block_class_as_documented():
    stem_class, block_class, stem_calls, block_calls = recorders()
    AnyNet(
        stem_class=stem_class,
        stem_width=4,
        block_class=block_class,
        depths=[1, 3, 2],
        widths=[8, 16, 16],
        group_widths=[4, 8, 2],
        strides=[2, 1, 2],
        bottleneck_ratios=[1.0, 0.5, 0.25],
        se_ratio=0.25,
        activation_class=nn.Tanh,
        norm="FrozenBN",
    )
    # the stem takes the 3 channels of an image
    assert stem_calls == [(3, 4, "FrozenBN", nn.Tanh)]
    first = {"bot_mul": 1.0, "group_w": 4, "se_r": 0.25}
    second = {"bot_mul": 0.5, "group_w": 8, "se_r": 0.25}
    third = {"bot_mul": 0.25, "group_w": 2, "se_r": 0.25}
    # the first block of a stage takes the stage's stride and the width before it, the others
    # stride 1 and the stage's own width
    assert block_calls == [
        (4, 8, 2, "FrozenBN", nn.Tanh, first),
        (8, 16, 1, "FrozenBN", nn.Tanh, second),
        (16, 16, 1, "FrozenBN", nn.Tanh, second),
        (16, 16, 1, "FrozenBN", nn.Tanh, second),
        (16, 16, 2, "FrozenBN", nn.Tanh, third),
        (16, 16, 1, "FrozenBN", nn.Tanh, third),
    ]


def test_anynet_default_norm_is_bn_and_children_are_stem_and_stages():
    stem_class, block_class, stem_calls, block_calls = recorders()
    model = AnyNet(
        stem_class=stem_class,
        stem_width=4,
        block_class=block_class,
        depths=[1, 2],
        widths=[8, 16],
        group_widths=[4, 8],
        strides=[2, 2],
        bottleneck_ratios=[1.0, 1.0],
        se_ratio=0.0,
        activation_class=nn.ReLU,
    )
    assert stem_calls == [(3, 4, "BN", nn.ReLU)]
    assert [call[3] for call in block_calls] == ["BN", "BN", "BN"]
    children = dict(model.named_children())
    assert list(children) == ["stem", "s1", "s2"]
    assert [len(list(children[name].children())) for name in ("s1", "s2")] == [1, 2]


def test_anynet_output_shape_default_is_last_stage():
    model = small_anynet()
    assert model.output_shape() == {"s2": ShapeSpec(channels=8, stride=4)}
    out = model(image(3, 8))
    assert list(out) == ["s2"]
    assert tuple(out["s2"].shape) == (2, 8, 2, 2)


def test_anynet_output_shape_strides_and_channels():
    stem_class, block_class, stem_calls, block_calls = recorders(stem_stride=3)
    model = AnyNet(
        stem_class=stem_class,
        stem_width=5,
        block_class=block_class,
        depths=[1, 3, 2],
        widths=[8, 16, 24],
        group_widths=[1, 1, 1],
        strides=[2, 1, 2],
        bottleneck_ratios=[1.0, 1.0, 1.0],
        se_ratio=0.0,
        activation_class=nn.ReLU,
        out_features=["stem", "s1", "s2", "s3"],
    )
    shapes = model.output_shape()
    # the stride of a stage multiplies the strides before it, starting with the stem's
    assert shapes == {
        "stem": ShapeSpec(channels=5, stride=3),
        "s1": ShapeSpec(channels=8, stride=6),
        "s2": ShapeSpec(channels=16, stride=6),
        "s3": ShapeSpec(channels=24, stride=12),
    }
    for spec in shapes.values():
        assert isinstance(spec, ShapeSpec)
        assert isinstance(spec.stride, int)
        assert isinstance(spec.channels, int)
        assert spec.height is None and spec.width is None


@pytest.mark.parametrize("stem_class, stem_stride, size", [(SimpleStem, 2, 16), (ResStem, 4, 8)])
def test_anynet_with_each_stem(stem_class, stem_stride, size):
    model = small_anynet(stem_class=stem_class, out_features=["stem", "s1", "s2"])
    assert model.output_shape() == {
        "stem": ShapeSpec(channels=4, stride=stem_stride),
        "s1": ShapeSpec(channels=4, stride=stem_stride),
        "s2": ShapeSpec(channels=8, stride=stem_stride * 2),
    }
    out = model(image(3, 32))
    assert {name: tuple(value.shape) for name, value in out.items()} == {
        "stem": (2, 4, size, size),
        "s1": (2, 4, size, size),
        "s2": (2, 8, size // 2, size // 2),
    }


def test_anynet_out_features_select_what_forward_returns():
    x = image(3, 8)
    model = fill(small_anynet(norm=Affine, out_features=["stem", "s1", "s2"]))
    full = model(x)
    assert set(full) == {"stem", "s1", "s2"}
    for names in (["stem"], ["s1"], ["s2", "stem"], ["s1", "s2"]):
        part_model = fill(small_anynet(norm=Affine, out_features=names))
        part = part_model(x)
        assert set(part) == set(names)
        assert set(part_model.output_shape()) == set(names)
        for name in names:
            assert torch.allclose(part[name], full[name], atol=1e-6)
            assert part_model.output_shape()[name] == model.output_shape()[name]


def test_anynet_rejects_unknown_out_feature():
    with pytest.raises(
        AssertionError, match="Available children: stem, s1, s2 does not include s3"
    ):
        small_anynet(out_features=["s1", "s3"])
    with pytest.raises(AssertionError, match="does not include res2"):
        small_anynet(out_features=["res2"])


def test_anynet_rejects_empty_out_features():
    with pytest.raises(AssertionError):
        small_anynet(out_features=[])


def test_anynet_rejects_input_that_is_not_4d():
    model = small_anynet()
    with pytest.raises(AssertionError, match=r"Model takes an input of shape \(N, C, H, W\)"):
        model(torch.zeros(3, 8, 8))
    with pytest.raises(AssertionError, match=r"Got torch.Size\(\[1, 1, 3, 8, 8\]\) instead!"):
        model(torch.zeros(1, 1, 3, 8, 8))
    # the same model still takes a 4d input afterwards
    assert tuple(model(torch.zeros(1, 3, 8, 8))["s2"].shape) == (1, 8, 2, 2)


def test_anynet_requires_keyword_arguments():
    with pytest.raises(TypeError):
        AnyNet(SimpleStem, 4, ResBasicBlock, [1], [4], [1], [1], [1.0], 0.0, nn.ReLU)


# ---------------------------------------------------------------- forward


def test_anynet_forward_chains_stem_and_blocks_basic():
    model = fill(small_anynet(norm=Affine, out_features=["stem", "s1", "s2"]))
    stem = fill(SimpleStem(3, 4, Affine, nn.ReLU))
    block_11 = fill(ResBasicBlock(4, 4, 1, Affine, nn.ReLU, None))
    block_12 = fill(ResBasicBlock(4, 4, 1, Affine, nn.ReLU, None))
    block_21 = fill(ResBasicBlock(4, 8, 2, Affine, nn.ReLU, None))
    x = image(3, 16)
    out = model(x)
    stem_out = stem(x)
    s1_out = block_12(block_11(stem_out))
    s2_out = block_21(s1_out)
    assert tuple(out["s2"].shape) == (2, 8, 4, 4)
    assert torch.allclose(out["stem"], stem_out, atol=1e-5)
    assert torch.allclose(out["s1"], s1_out, atol=1e-5)
    assert torch.allclose(out["s2"], s2_out, atol=1e-5)


def test_anynet_forward_chains_stem_and_blocks_bottleneck_with_se():
    model = AnyNet(
        stem_class=ResStem,
        stem_width=4,
        block_class=ResBottleneckBlock,
        depths=[1, 2],
        widths=[8, 12],
        group_widths=[2, 3],
        strides=[2, 2],
        bottleneck_ratios=[1.0, 0.5],
        se_ratio=0.25,
        activation_class=nn.Tanh,
        norm=Affine,
        out_features=["s1", "s2"],
    )
    fill(model)
    stem = fill(ResStem(3, 4, Affine, nn.Tanh))
    first = {"bot_mul": 1.0, "group_w": 2, "se_r": 0.25}
    second = {"bot_mul": 0.5, "group_w": 3, "se_r": 0.25}
    block_11 = fill(ResBottleneckBlock(4, 8, 2, Affine, nn.Tanh, first))
    block_21 = fill(ResBottleneckBlock(8, 12, 2, Affine, nn.Tanh, second))
    block_22 = fill(ResBottleneckBlock(12, 12, 1, Affine, nn.Tanh, second))
    x = image(3, 32)
    out = model(x)
    s1_out = block_11(stem(x))
    s2_out = block_22(block_21(s1_out))
    assert tuple(out["s1"].shape) == (2, 8, 4, 4)
    assert tuple(out["s2"].shape) == (2, 12, 2, 2)
    assert torch.allclose(out["s1"], s1_out, atol=1e-5)
    assert torch.allclose(out["s2"], s2_out, atol=1e-5)


def test_anynet_forward_with_vanilla_blocks_pinned_values():
    model = AnyNet(
        stem_class=SimpleStem,
        stem_width=2,
        block_class=VanillaBlock,
        depths=[1, 1],
        widths=[2, 3],
        group_widths=[1, 1],
        strides=[2, 2],
        bottleneck_ratios=[1.0, 1.0],
        se_ratio=0.0,
        activation_class=nn.ReLU,
        norm=Affine,
        out_features=["s1", "s2"],
    )
    fill(model)
    out = model(image(3, 8, batch=1))
    assert tuple(out["s1"].shape) == (1, 2, 2, 2)
    assert tuple(out["s2"].shape) == (1, 3, 1, 1)
    assert out["s1"].flatten().tolist() == pytest.approx(VANILLA_S1_VALUES, abs=1e-4)
    assert out["s2"].flatten().tolist() == pytest.approx(VANILLA_S2_VALUES, abs=1e-4)


# ---------------------------------------------------------------- freeze


def trainable(module):
    return [parameter.requires_grad for parameter in module.parameters()]


def norm_counts(module):
    batch = sum(isinstance(m, nn.BatchNorm2d) for m in module.modules())
    frozen = sum(isinstance(m, FrozenBatchNorm2d) for m in module.modules())
    return batch, frozen


def assert_frozen(module, total_norms):
    flags = trainable(module)
    assert len(flags) > 0 and not any(flags)
    assert norm_counts(module) == (0, total_norms)


def assert_trainable(module, total_norms):
    flags = trainable(module)
    assert len(flags) > 0 and all(flags)
    assert norm_counts(module) == (total_norms, 0)


# SimpleStem has one norm; in small_anynet() the stage s1 has two blocks with an identity
# shortcut (two norms each) and s2 one block with a projection (three norms)
NORMS = {"stem": 1, "s1": 4, "s2": 3}


@pytest.mark.parametrize("freeze_at", [0, 1, 2, 3, 4, 100, -1])
def test_anynet_freeze_at_in_constructor(freeze_at):
    model = small_anynet(freeze_at=freeze_at)
    children = dict(model.named_children())
    for position, name in enumerate(["stem", "s1", "s2"], start=1):
        if freeze_at >= position:
            assert_frozen(children[name], NORMS[name])
        else:
            assert_trainable(children[name], NORMS[name])


def test_anynet_freeze_sequence():
    model = small_anynet()
    for name, child in model.named_children():
        assert_trainable(child, NORMS[name])

    # the default freezes nothing
    returned = model.freeze()
    assert isinstance(returned, AnyNet)
    for name, child in returned.named_children():
        assert_trainable(child, NORMS[name])

    # 1 freezes the stem only
    returned = model.freeze(1)
    assert isinstance(returned, AnyNet)
    children = dict(model.named_children())
    assert_frozen(children["stem"], 1)
    assert_trainable(children["s1"], 4)
    assert_trainable(children["s2"], 3)
    assert norm_counts(returned) == (7, 1)

    # the same call again changes nothing
    model.freeze(1)
    children = dict(model.named_children())
    assert_frozen(children["stem"], 1)
    assert_trainable(children["s1"], 4)
    assert_trainable(children["s2"], 3)

    # 2 adds the first stage, and a later smaller number does not unfreeze
    model.freeze(2)
    model.freeze(0)
    children = dict(model.named_children())
    assert_frozen(children["stem"], 1)
    assert_frozen(children["s1"], 4)
    assert_trainable(children["s2"], 3)

    model.freeze(3)
    for name, child in model.named_children():
        assert_frozen(child, NORMS[name])
    assert model.output_shape() == {"s2": ShapeSpec(channels=8, stride=4)}


def test_anynet_frozen_model_computes_what_eval_mode_computed():
    model = small_anynet(out_features=["stem", "s1", "s2"])
    x = image(3, 16)
    model.eval()
    with torch.no_grad():
        before = model(x)
    model.freeze(3)
    model.train()
    buffers = {name: value.clone() for name, value in model.named_buffers()}
    with torch.no_grad():
        after = model(x)
    assert set(after) == {"stem", "s1", "s2"}
    for name in after:
        assert torch.allclose(after[name], before[name], atol=1e-5)
    # frozen norms keep their statistics in train mode
    assert all(torch.equal(value, buffers[name]) for name, value in model.named_buffers())


def test_anynet_partly_frozen_model_gets_gradients_for_the_rest_only():
    model = small_anynet(freeze_at=2)
    model.train()
    out = model(image(3, 16))
    out["s2"].sum().backward()
    children = dict(model.named_children())
    for name in ("stem", "s1"):
        assert all(parameter.grad is None for parameter in children[name].parameters())
    grads = [parameter.grad for parameter in children["s2"].parameters()]
    assert len(grads) > 0
    assert all(grad is not None for grad in grads)


VANILLA_S1_VALUES = [0.49392, 0.386917, 0.060338, 0.0, 0.496373, 0.394104, 0.066217, 0.0]
VANILLA_S2_VALUES = [0.352784, 0.361423, 0.369778]
