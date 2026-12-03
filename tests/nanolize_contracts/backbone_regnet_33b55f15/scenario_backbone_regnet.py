# Scenarios of the RegNet backbone: each function gives one input and returns what it shows.
import torch
from torch import nn

from detectron2.modeling.backbone import RegNet
from detectron2.modeling.backbone.regnet import (
    AnyNet,
    ResBasicBlock,
    ResBottleneckBlock,
    ResStem,
    SimpleStem,
    VanillaBlock,
)


def image(channels, size, batch=1):
    count = batch * channels * size * size
    values = torch.arange(count, dtype=torch.float32)
    return torch.cos(values * 0.37).reshape(batch, channels, size, size)


def shapes(model):
    return [(name, spec.channels, spec.stride) for name, spec in model.output_shape().items()]


def anynet(**overrides):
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
        norm="FrozenBN",
    )
    kwargs.update(overrides)
    return AnyNet(**kwargs)


def regnet(**overrides):
    kwargs = dict(
        stem_class=SimpleStem,
        stem_width=8,
        block_class=ResBottleneckBlock,
        depth=6,
        w_a=8.0,
        w_0=8,
        w_m=2.0,
        group_width=4,
        norm="FrozenBN",
        out_features=["stem", "s1", "s2", "s3", "s4"],
    )
    kwargs.update(overrides)
    return RegNet(**kwargs)


def trainable_by_child(model):
    return [
        (name, sorted({parameter.requires_grad for parameter in child.parameters()}))
        for name, child in model.named_children()
    ]


def scenario_anynet_input_three_dims():
    return anynet()(torch.zeros(3, 8, 8))


def scenario_anynet_input_two_dims():
    return anynet()(torch.zeros(8, 8))


def scenario_anynet_out_features_unknown_name():
    return anynet(out_features=["s1", "res5"])


def scenario_anynet_out_features_empty_list():
    return anynet(out_features=[])


def scenario_anynet_out_features_reversed_order():
    model = anynet(out_features=["s2", "s1", "stem"])
    out = model(image(3, 8))
    return shapes(model), [(name, tuple(value.shape)) for name, value in out.items()]


def scenario_anynet_default_out_features():
    model = anynet()
    out = model(image(3, 8))
    return shapes(model), [(name, tuple(value.shape)) for name, value in out.items()]


def scenario_anynet_res_stem_three_stages_output_shape():
    model = anynet(
        stem_class=ResStem,
        depths=[1, 2, 1],
        widths=[4, 8, 8],
        group_widths=[1, 1, 1],
        strides=[2, 1, 2],
        bottleneck_ratios=[1.0, 1.0, 1.0],
        out_features=["stem", "s1", "s2", "s3"],
    )
    return shapes(model), [name for name, child in model.named_children()]


def scenario_anynet_vanilla_blocks_without_norm_forward():
    model = anynet(block_class=VanillaBlock, norm="", out_features=["stem", "s2"])
    out = model(image(3, 8))
    kinds = sorted({parameter.dim() for parameter in model.parameters()})
    return shapes(model), [(name, tuple(value.shape)) for name, value in out.items()], kinds


def scenario_anynet_batch_of_zero_images():
    out = anynet(out_features=["stem", "s1", "s2"])(torch.zeros(0, 3, 8, 8))
    return [(name, tuple(value.shape)) for name, value in out.items()]


def scenario_anynet_freeze_at_two_in_constructor():
    return trainable_by_child(anynet(norm="BN", freeze_at=2))


def scenario_anynet_freeze_one_then_three_then_zero():
    model = anynet(norm="BN")
    states = [trainable_by_child(model)]
    for freeze_at in (1, 3, 0):
        model.freeze(freeze_at)
        states.append(trainable_by_child(model))
    return states


def scenario_anynet_freeze_negative():
    model = anynet(norm="BN")
    model.freeze(-3)
    return trainable_by_child(model)


def scenario_regnet_x_400mf_output_shape():
    model = regnet(stem_width=32, depth=22, w_a=24.48, w_0=24, w_m=2.54, group_width=16)
    blocks = [(name, len(list(child.children()))) for name, child in model.named_children()]
    return shapes(model), blocks


def scenario_regnet_y_800mf_with_se_output_shape():
    model = regnet(
        stem_width=32, depth=14, w_a=38.84, w_0=56, w_m=2.4, group_width=16, se_ratio=0.25
    )
    blocks = [(name, len(list(child.children()))) for name, child in model.named_children()]
    return shapes(model), blocks


def scenario_regnet_group_width_not_dividing_widths():
    return shapes(regnet(group_width=6))


def scenario_regnet_group_width_larger_than_widths():
    return shapes(regnet(group_width=100))


def scenario_regnet_bottleneck_ratio_half():
    return shapes(regnet(group_width=6, bottleneck_ratio=0.5))


def scenario_regnet_stride_one():
    return shapes(regnet(stride=1))


def scenario_regnet_depth_one():
    return shapes(regnet(depth=1, out_features=None))


def scenario_regnet_w_a_zero_single_stage():
    return shapes(regnet(w_a=0, out_features=["stem", "s1"]))


def scenario_regnet_w_a_zero_asks_for_second_stage():
    return shapes(regnet(w_a=0, out_features=["s2"]))


def scenario_regnet_w_0_not_multiple_of_eight():
    return shapes(regnet(w_0=12))


def scenario_regnet_w_m_equal_one():
    return shapes(regnet(w_m=1.0))


def scenario_regnet_negative_w_a():
    return shapes(regnet(w_a=-0.5))


def scenario_regnet_group_width_zero():
    return shapes(regnet(group_width=0))


def scenario_regnet_default_norm_eval_forward_shapes():
    model = regnet(depth=4, norm="BN", out_features=["stem", "s1", "s2", "s3"]).eval()
    with torch.no_grad():
        out = model(image(3, 32, batch=2))
    return [(name, tuple(value.shape)) for name, value in out.items()]
