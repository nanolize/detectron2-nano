# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# The module names are those of https://github.com/facebookresearch/pycls, so that its
# converted weights load.

import numpy as np
from torch import nn

from detectron2.layers.batch_norm import get_norm
from detectron2.layers.blocks import CNNBlockBase

from .backbone import Backbone

__all__ = [
    "AnyNet",
    "RegNet",
    "ResStem",
    "SimpleStem",
    "VanillaBlock",
    "ResBasicBlock",
    "ResBottleneckBlock",
]


def conv2d(w_in, w_out, k, *, stride=1, groups=1, bias=False):
    assert k % 2 == 1, "Only odd size kernels supported to avoid padding issues."
    return nn.Conv2d(w_in, w_out, k, stride=stride, padding=(k - 1) // 2, groups=groups, bias=bias)


def gap2d():
    return nn.AdaptiveAvgPool2d((1, 1))


def pool2d(k, *, stride=1):
    assert k % 2 == 1, "Only odd size kernels supported to avoid padding issues."
    return nn.MaxPool2d(k, stride=stride, padding=(k - 1) // 2)


def init_weights(m):
    if isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
        m.weight.data.normal_(mean=0.0, std=np.sqrt(2.0 / fan_out))
    elif isinstance(m, nn.BatchNorm2d):
        m.weight.data.fill_(1.0)
        m.bias.data.zero_()
    elif isinstance(m, nn.Linear):
        m.weight.data.normal_(mean=0.0, std=0.01)
        m.bias.data.zero_()


def _run_children(module, x):
    for layer in module.children():
        x = layer(x)
    return x


def _conv_bn_af(module, prefix, w_in, w_out, k, norm, activation_class=None, **conv_args):
    """Adds conv "<prefix>", norm "<prefix>_bn" and, with an activation, "<prefix>_af" to module."""
    setattr(module, prefix, conv2d(w_in, w_out, k, **conv_args))
    setattr(module, prefix + "_bn", get_norm(norm, w_out))
    if activation_class is not None:
        setattr(module, prefix + "_af", activation_class())


class ResStem(CNNBlockBase):
    def __init__(self, w_in, w_out, norm, activation_class):
        super().__init__(w_in, w_out, 4)
        self.conv = conv2d(w_in, w_out, 7, stride=2)
        self.bn = get_norm(norm, w_out)
        self.af = activation_class()
        self.pool = pool2d(3, stride=2)

    def forward(self, x):
        return _run_children(self, x)


class SimpleStem(CNNBlockBase):
    def __init__(self, w_in, w_out, norm, activation_class):
        super().__init__(w_in, w_out, 2)
        self.conv = conv2d(w_in, w_out, 3, stride=2)
        self.bn = get_norm(norm, w_out)
        self.af = activation_class()

    def forward(self, x):
        return _run_children(self, x)


class SE(nn.Module):
    def __init__(self, w_in, w_se, activation_class):
        super().__init__()
        self.avg_pool = gap2d()
        self.f_ex = nn.Sequential(
            conv2d(w_in, w_se, 1, bias=True),
            activation_class(),
            conv2d(w_se, w_in, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.f_ex(self.avg_pool(x))


class VanillaBlock(CNNBlockBase):
    def __init__(self, w_in, w_out, stride, norm, activation_class, _params):
        super().__init__(w_in, w_out, stride)
        _conv_bn_af(self, "a", w_in, w_out, 3, norm, activation_class, stride=stride)
        _conv_bn_af(self, "b", w_out, w_out, 3, norm, activation_class)

    def forward(self, x):
        return _run_children(self, x)


class BasicTransform(nn.Module):
    def __init__(self, w_in, w_out, stride, norm, activation_class, _params):
        super().__init__()
        _conv_bn_af(self, "a", w_in, w_out, 3, norm, activation_class, stride=stride)
        _conv_bn_af(self, "b", w_out, w_out, 3, norm)
        self.b_bn.final_bn = True

    def forward(self, x):
        return _run_children(self, x)


class BottleneckTransform(nn.Module):
    """params: "bot_mul" is the width of the 3x3 conv relative to w_out, "group_w" its group
    width, and "se_r" the width of the squeeze-and-excitation relative to w_in (0: none)."""

    def __init__(self, w_in, w_out, stride, norm, activation_class, params):
        super().__init__()
        w_b = int(round(w_out * params["bot_mul"]))
        w_se = int(round(w_in * params["se_r"]))
        groups = w_b // params["group_w"]
        _conv_bn_af(self, "a", w_in, w_b, 1, norm, activation_class)
        _conv_bn_af(self, "b", w_b, w_b, 3, norm, activation_class, stride=stride, groups=groups)
        self.se = SE(w_b, w_se, activation_class) if w_se else None
        _conv_bn_af(self, "c", w_b, w_out, 1, norm)
        self.c_bn.final_bn = True

    def forward(self, x):
        return _run_children(self, x)


def _init_res_block(block, transform_class, w_in, w_out, stride, norm, activation_class, params):
    """Sets up x + F(x), with a 1x1 projection of x where shape or stride change."""
    block.proj, block.bn = None, None
    if (w_in != w_out) or (stride != 1):
        block.proj = conv2d(w_in, w_out, 1, stride=stride)
        block.bn = get_norm(norm, w_out)
    block.f = transform_class(w_in, w_out, stride, norm, activation_class, params)
    block.af = activation_class()


def _res_forward(block, x):
    x_p = block.bn(block.proj(x)) if block.proj else x
    return block.af(x_p + block.f(x))


class ResBasicBlock(CNNBlockBase):
    def __init__(self, w_in, w_out, stride, norm, activation_class, params):
        super().__init__(w_in, w_out, stride)
        _init_res_block(self, BasicTransform, w_in, w_out, stride, norm, activation_class, params)

    def forward(self, x):
        return _res_forward(self, x)


class ResBottleneckBlock(CNNBlockBase):
    def __init__(self, w_in, w_out, stride, norm, activation_class, params):
        super().__init__(w_in, w_out, stride)
        _init_res_block(
            self, BottleneckTransform, w_in, w_out, stride, norm, activation_class, params
        )

    def forward(self, x):
        return _res_forward(self, x)


class AnyStage(nn.Module):
    def __init__(self, w_in, w_out, stride, d, block_class, norm, activation_class, params):
        super().__init__()
        for i in range(d):
            self.add_module(
                "b{}".format(i + 1),
                block_class(w_in, w_out, stride, norm, activation_class, params),
            )
            stride, w_in = 1, w_out

    def forward(self, x):
        return _run_children(self, x)


class AnyNet(Backbone):
    def __init__(
        self,
        *,
        stem_class,
        stem_width,
        block_class,
        depths,
        widths,
        group_widths,
        strides,
        bottleneck_ratios,
        se_ratio,
        activation_class,
        freeze_at=0,
        norm="BN",
        out_features=None,
    ):
        """depths, widths, group_widths, strides and bottleneck_ratios hold one value per
        stage; the stages are named "s1", "s2", ... and out_features defaults to the last."""
        super().__init__()
        self.stem = stem_class(3, stem_width, norm, activation_class)

        current_stride = self.stem.stride
        self._out_feature_strides = {"stem": current_stride}
        self._out_feature_channels = {"stem": self.stem.out_channels}
        self.stages_and_names = []
        prev_w = stem_width

        for i, (d, w, s, b, g) in enumerate(
            zip(depths, widths, strides, bottleneck_ratios, group_widths)
        ):
            params = {"bot_mul": b, "group_w": g, "se_r": se_ratio}
            stage = AnyStage(prev_w, w, s, d, block_class, norm, activation_class, params)
            name = "s{}".format(i + 1)
            self.add_module(name, stage)
            self.stages_and_names.append((stage, name))
            blocks = list(stage.children())
            current_stride = int(current_stride * np.prod([k.stride for k in blocks]))
            self._out_feature_strides[name] = current_stride
            self._out_feature_channels[name] = blocks[-1].out_channels
            prev_w = w

        self.apply(init_weights)

        if out_features is None:
            out_features = [name]
        self._out_features = out_features
        assert len(self._out_features)
        children = [x[0] for x in self.named_children()]
        for out_feature in self._out_features:
            assert out_feature in children, "Available children: {} does not include {}".format(
                ", ".join(children), out_feature
            )
        self.freeze(freeze_at)

    def forward(self, x):
        assert x.dim() == 4, f"Model takes an input of shape (N, C, H, W). Got {x.shape} instead!"
        outputs = {}
        x = self.stem(x)
        if "stem" in self._out_features:
            outputs["stem"] = x
        for stage, name in self.stages_and_names:
            x = stage(x)
            if name in self._out_features:
                outputs[name] = x
        return outputs

    def output_shape(self):
        return super().output_shape()

    def freeze(self, freeze_at=0):
        """Freezes the stem (freeze_at >= 1) and the first freeze_at - 1 stages."""
        if freeze_at >= 1:
            self.stem.freeze()
        for idx, (stage, _) in enumerate(self.stages_and_names, start=2):
            if freeze_at >= idx:
                for block in stage.children():
                    block.freeze()
        return self


def adjust_block_compatibility(ws, bs, gs):
    """Rounds the widths so that each stage's bottleneck width is a multiple of its group
    width, which is capped at the bottleneck width. Returns (ws, bs, gs)."""
    assert len(ws) == len(bs) == len(gs)
    assert all(w > 0 and b > 0 and g > 0 for w, b, g in zip(ws, bs, gs))
    vs = [int(max(1, w * b)) for w, b in zip(ws, bs)]
    gs = [int(min(g, v)) for g, v in zip(gs, vs)]
    ms = [np.lcm(g, b) if b > 1 else g for g, b in zip(gs, bs)]
    vs = [max(m, int(round(v / m) * m)) for v, m in zip(vs, ms)]
    ws = [int(v / b) for v, b in zip(vs, bs)]
    assert all(w * b % g == 0 for w, b, g in zip(ws, bs, gs))
    return ws, bs, gs


def generate_regnet_parameters(w_a, w_0, w_m, d, q=8):
    """Per-block widths w_0 + w_a * j are quantized to w_0 * w_m**k, rounded to multiples
    of q; equal widths form a stage. Returns (stage widths, stage depths, number of stages,
    largest k + 1, per-block widths, unquantized per-block widths)."""
    assert w_a >= 0 and w_0 > 0 and w_m > 1 and w_0 % q == 0
    ws_cont = np.arange(d) * w_a + w_0
    ks = np.round(np.log(ws_cont / w_0) / np.log(w_m))
    ws_all = np.round(np.divide(w_0 * np.power(w_m, ks), q)).astype(int) * q
    ws, ds = np.unique(ws_all, return_counts=True)
    return ws.tolist(), ds.tolist(), len(ws), ks.max() + 1, ws_all.tolist(), ws_cont.tolist()


class RegNet(AnyNet):
    def __init__(
        self,
        *,
        stem_class,
        stem_width,
        block_class,
        depth,
        w_a,
        w_0,
        w_m,
        group_width,
        stride=2,
        bottleneck_ratio=1.0,
        se_ratio=0.0,
        activation_class=None,
        freeze_at=0,
        norm="BN",
        out_features=None,
    ):
        """depth is the total number of blocks, w_0 the first width, w_a the width slope and
        w_m the quantization step; stride, bottleneck_ratio and group_width apply to every
        stage. activation_class defaults to an in-place ReLU."""
        ws, ds = generate_regnet_parameters(w_a, w_0, w_m, depth)[0:2]
        ws, bs, gs = adjust_block_compatibility(
            ws, [bottleneck_ratio] * len(ws), [group_width] * len(ws)
        )
        super().__init__(
            stem_class=stem_class,
            stem_width=stem_width,
            block_class=block_class,
            depths=ds,
            widths=ws,
            strides=[stride] * len(ws),
            group_widths=gs,
            bottleneck_ratios=bs,
            se_ratio=se_ratio,
            activation_class=(
                (lambda: nn.ReLU(inplace=True)) if activation_class is None else activation_class
            ),
            freeze_at=freeze_at,
            norm=norm,
            out_features=out_features,
        )
