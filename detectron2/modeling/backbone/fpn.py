# Copyright (c) Facebook, Inc. and its affiliates.
import math
import fvcore.nn.weight_init as weight_init
import torch
import torch.nn.functional as F
from torch import nn

from detectron2.layers.batch_norm import get_norm
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.layers.wrappers import Conv2d

from .backbone import Backbone
from .build import BACKBONE_REGISTRY
from .resnet import build_resnet_backbone

__all__ = ["build_resnet_fpn_backbone", "build_retinanet_resnet_fpn_backbone", "FPN"]


class FPN(Backbone):
    """Feature Pyramid Network: turns the bottom-up features in_features into "p<stage>"
    maps of out_channels channels, stage being log2 of the stride."""

    _fuse_type: torch.jit.Final[str]

    def __init__(
        self,
        bottom_up,
        in_features,
        out_channels,
        norm="",
        top_block=None,
        fuse_type="sum",
        square_pad=0,
    ):
        """in_features: names of bottom_up outputs, strides doubling from one to the next.
        top_block: module with attributes num_levels and in_feature (a bottom-up or FPN
        output name) that returns num_levels further maps, each at twice the stride.
        fuse_type: "sum" or "avg" of the lateral and the top-down feature."""
        super().__init__()
        assert isinstance(bottom_up, Backbone)
        assert in_features, in_features

        input_shapes = bottom_up.output_shape()
        strides = [input_shapes[f].stride for f in in_features]
        _assert_strides_are_log2_contiguous(strides)

        lateral_convs = []
        output_convs = []
        use_bias = norm == ""
        for stride, f in zip(strides, in_features):
            lateral_conv = Conv2d(
                input_shapes[f].channels,
                out_channels,
                kernel_size=1,
                bias=use_bias,
                norm=get_norm(norm, out_channels),
            )
            output_conv = Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=use_bias,
                norm=get_norm(norm, out_channels),
            )
            weight_init.c2_xavier_fill(lateral_conv)
            weight_init.c2_xavier_fill(output_conv)
            stage = int(math.log2(stride))
            self.add_module("fpn_lateral{}".format(stage), lateral_conv)
            self.add_module("fpn_output{}".format(stage), output_conv)
            lateral_convs.append(lateral_conv)
            output_convs.append(output_conv)
        # Top-down order: the coarsest map first.
        self.lateral_convs = lateral_convs[::-1]
        self.output_convs = output_convs[::-1]
        self.top_block = top_block
        self.in_features = tuple(in_features)
        self.bottom_up = bottom_up

        _set_pyramid_outputs(self, strides, top_block, out_channels)
        self._square_pad = square_pad
        assert fuse_type in {"avg", "sum"}
        self._fuse_type = fuse_type

    @property
    def size_divisibility(self):
        return self._size_divisibility

    @property
    def padding_constraints(self):
        return {"square_size": self._square_pad}

    def forward(self, x):
        bottom_up_features = self.bottom_up(x)
        results = []
        prev_features = self.lateral_convs[0](bottom_up_features[self.in_features[-1]])
        results.append(self.output_convs[0](prev_features))

        # TorchScript cannot slice the lists of convs, hence the skipped first round.
        for idx, (lateral_conv, output_conv) in enumerate(
            zip(self.lateral_convs, self.output_convs)
        ):
            if idx > 0:
                lateral_features = lateral_conv(bottom_up_features[self.in_features[-idx - 1]])
                prev_features = lateral_features + F.interpolate(
                    prev_features, scale_factor=2.0, mode="nearest"
                )
                if self._fuse_type == "avg":
                    prev_features /= 2
                results.insert(0, output_conv(prev_features))

        if self.top_block is not None:
            if self.top_block.in_feature in bottom_up_features:
                top_block_in_feature = bottom_up_features[self.top_block.in_feature]
            else:
                top_block_in_feature = results[self._out_features.index(self.top_block.in_feature)]
            results.extend(self.top_block(top_block_in_feature))
        assert len(self._out_features) == len(results)
        return {f: res for f, res in zip(self._out_features, results)}

    def output_shape(self):
        return super().output_shape()


def _set_pyramid_outputs(pyramid, strides, top_block, out_channels):
    """Names the outputs "p<log2 stride>", those of the top block continuing the series."""
    out_strides = {"p{}".format(int(math.log2(s))): s for s in strides}
    if top_block is not None:
        last = int(math.log2(strides[-1]))
        for s in range(last + 1, last + 1 + top_block.num_levels):
            out_strides["p{}".format(s)] = 2**s
    pyramid._out_feature_strides = out_strides
    pyramid._out_features = list(out_strides.keys())
    pyramid._out_feature_channels = {k: out_channels for k in pyramid._out_features}
    pyramid._size_divisibility = strides[-1]


def _assert_strides_are_log2_contiguous(strides):
    for prev, stride in zip(strides, strides[1:]):
        assert stride == 2 * prev, "Strides {} {} are not log2 contiguous".format(stride, prev)


class LastLevelMaxPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_levels = 1
        self.in_feature = "p5"

    def forward(self, x):
        return [F.max_pool2d(x, kernel_size=1, stride=2, padding=0)]


class LastLevelP6P7(nn.Module):
    def __init__(self, in_channels, out_channels, in_feature="res5"):
        super().__init__()
        self.num_levels = 2
        self.in_feature = in_feature
        self.p6 = nn.Conv2d(in_channels, out_channels, 3, 2, 1)
        self.p7 = nn.Conv2d(out_channels, out_channels, 3, 2, 1)
        for module in [self.p6, self.p7]:
            weight_init.c2_xavier_fill(module)

    def forward(self, c5):
        p6 = self.p6(c5)
        return [p6, self.p7(F.relu(p6))]


def _resnet_fpn(cfg, input_shape, make_top_block):
    bottom_up = build_resnet_backbone(cfg, input_shape)
    out_channels = cfg.MODEL.FPN.OUT_CHANNELS
    return FPN(
        bottom_up=bottom_up,
        in_features=cfg.MODEL.FPN.IN_FEATURES,
        out_channels=out_channels,
        norm=cfg.MODEL.FPN.NORM,
        top_block=make_top_block(bottom_up, out_channels),
        fuse_type=cfg.MODEL.FPN.FUSE_TYPE,
    )


@BACKBONE_REGISTRY.register()
def build_resnet_fpn_backbone(cfg, input_shape: ShapeSpec):
    return _resnet_fpn(cfg, input_shape, lambda bottom_up, out_channels: LastLevelMaxPool())


@BACKBONE_REGISTRY.register()
def build_retinanet_resnet_fpn_backbone(cfg, input_shape: ShapeSpec):
    return _resnet_fpn(
        cfg,
        input_shape,
        lambda bottom_up, out_channels: LastLevelP6P7(
            bottom_up.output_shape()["res5"].channels, out_channels
        ),
    )
