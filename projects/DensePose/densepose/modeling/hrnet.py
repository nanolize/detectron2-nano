# Copyright (c) Facebook, Inc. and its affiliates.
# ------------------------------------------------------------------------------
# Copyright (c) Microsoft
# Licensed under the MIT License.
# Written by Bin Xiao (leoxiaobin@gmail.com)
# Modified by Bowen Cheng (bcheng9@illinois.edu)
# Adapted from https://github.com/HRNet/Higher-HRNet-Human-Pose-Estimation/blob/master/lib/models/pose_higher_hrnet.py  # noqa
# ------------------------------------------------------------------------------
import logging
import torch.nn as nn

from detectron2.layers.shape_spec import ShapeSpec
from detectron2.modeling.backbone.backbone import Backbone
from detectron2.modeling.backbone.build import BACKBONE_REGISTRY

logger = logging.getLogger(__name__)

__all__ = ["build_pose_hrnet_backbone", "PoseHigherResolutionNet"]


def _conv_bn(in_channels, out_channels, kernel_size, stride=1, relu=False):
    layers = [
        nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding=kernel_size // 2, bias=False
        ),
        nn.BatchNorm2d(out_channels),
    ]
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += x if self.downsample is None else self.downsample(x)
        return self.relu(out)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += x if self.downsample is None else self.downsample(x)
        return self.relu(out)


def _make_blocks(block, inplanes, planes, num_blocks, stride=1):
    """`num_blocks` residual blocks; the first one maps `inplanes` to `planes * block.expansion`."""
    outplanes = planes * block.expansion
    downsample = None
    if stride != 1 or inplanes != outplanes:
        downsample = _conv_bn(inplanes, outplanes, 1, stride)
    layers = [block(inplanes, planes, stride, downsample)]
    layers += [block(outplanes, planes) for _ in range(1, num_blocks)]
    return nn.Sequential(*layers)


class HighResolutionModule(nn.Module):
    """
    Building block of PoseHigherResolutionNet (https://arxiv.org/abs/1908.10357): parallel
    branches of `blocks` at decreasing resolutions, followed by fusion across the branches.
    `num_blocks` and `num_channels` are per branch; `num_inchannels` is updated in place to the
    output channels. Without `multi_scale_output` only the first branch is output.
    """

    def __init__(
        self,
        num_branches,
        blocks,
        num_blocks,
        num_inchannels,
        num_channels,
        multi_scale_output=True,
    ):
        super().__init__()
        self._check_branches(num_branches, blocks, num_blocks, num_inchannels, num_channels)
        self.num_inchannels = num_inchannels
        self.num_branches = num_branches
        self.multi_scale_output = multi_scale_output

        branches = []
        for i in range(num_branches):
            branches.append(_make_blocks(blocks, num_inchannels[i], num_channels[i], num_blocks[i]))
            num_inchannels[i] = num_channels[i] * blocks.expansion
        self.branches = nn.ModuleList(branches)
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(True)

    def _check_branches(self, num_branches, blocks, num_blocks, num_inchannels, num_channels):
        for name, values in (
            ("NUM_BLOCKS", num_blocks),
            ("NUM_CHANNELS", num_channels),
            ("NUM_INCHANNELS", num_inchannels),
        ):
            if num_branches != len(values):
                error_msg = "NUM_BRANCHES({}) <> {}({})".format(num_branches, name, len(values))
                logger.error(error_msg)
                raise ValueError(error_msg)

    def _make_fuse_layers(self):
        if self.num_branches == 1:
            return None
        channels = self.num_inchannels
        fuse_layers = []
        for i in range(self.num_branches if self.multi_scale_output else 1):
            fuse_layer = []
            for j in range(self.num_branches):
                if j > i:
                    layer = nn.Sequential(
                        *_conv_bn(channels[j], channels[i], 1),
                        nn.Upsample(scale_factor=2 ** (j - i), mode="nearest"),
                    )
                elif j == i:
                    layer = None
                else:
                    # i - j stride 2 convs; only the last one changes the channels and has no ReLU
                    layer = nn.Sequential(
                        *[_conv_bn(channels[j], channels[j], 3, 2, relu=True) for _ in range(i - j - 1)],
                        _conv_bn(channels[j], channels[i], 3, 2),
                    )
                fuse_layer.append(layer)
            fuse_layers.append(nn.ModuleList(fuse_layer))
        return nn.ModuleList(fuse_layers)

    def get_num_inchannels(self):
        return self.num_inchannels

    def forward(self, x):
        if self.num_branches == 1:
            return [self.branches[0](x[0])]
        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])
        x_fuse = []
        for i, fuse_layer in enumerate(self.fuse_layers):
            y = x[0] if i == 0 else fuse_layer[0](x[0])
            for j in range(1, self.num_branches):
                if i == j:
                    y = y + x[j]
                else:
                    y = y + fuse_layer[j](x[j])[:, :, : y.shape[2], : y.shape[3]]
            x_fuse.append(self.relu(y))
        return x_fuse


blocks_dict = {"BASIC": BasicBlock, "BOTTLENECK": Bottleneck}


class PoseHigherResolutionNet(Backbone):
    """
    HighResolutionModules tied together with conv nets (https://arxiv.org/abs/1908.10357),
    adapted to HRFPN: outputs the branches of the last stage as "p1", "p2", ...
    """

    def __init__(self, cfg, **kwargs):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = _make_blocks(Bottleneck, cfg.MODEL.HRNET.STEM_INPLANES, 64, 4)
        self.inplanes = 64 * Bottleneck.expansion

        channels = [256]
        for i in (2, 3, 4):
            stage_cfg = cfg.MODEL.HRNET["STAGE%d" % i]
            setattr(self, "stage%d_cfg" % i, stage_cfg)
            expansion = blocks_dict[stage_cfg.BLOCK].expansion
            num_channels = [c * expansion for c in stage_cfg.NUM_CHANNELS]
            setattr(
                self, "transition%d" % (i - 1), self._make_transition_layer(channels, num_channels)
            )
            stage, channels = self._make_stage(stage_cfg, num_channels)
            setattr(self, "stage%d" % i, stage)

        self._out_features = []
        self._out_feature_channels = {}
        self._out_feature_strides = {}
        for i in range(cfg.MODEL.HRNET.STAGE4.NUM_BRANCHES):
            name = "p%d" % (i + 1)
            self._out_features.append(name)
            self._out_feature_channels[name] = cfg.MODEL.HRNET.STAGE4.NUM_CHANNELS[i]
            self._out_feature_strides[name] = 1

    def _make_transition_layer(self, num_channels_pre_layer, num_channels_cur_layer):
        num_branches_pre = len(num_channels_pre_layer)
        transition_layers = []
        for i, channels in enumerate(num_channels_cur_layer):
            if i < num_branches_pre:
                layer = None
                if channels != num_channels_pre_layer[i]:
                    layer = _conv_bn(num_channels_pre_layer[i], channels, 3, relu=True)
            else:
                # a new branch: downsample the last previous branch i + 1 - num_branches_pre times
                inchannels = num_channels_pre_layer[-1]
                layer = nn.Sequential(
                    *[
                        _conv_bn(inchannels, inchannels, 3, 2, relu=True)
                        for _ in range(i - num_branches_pre)
                    ],
                    _conv_bn(inchannels, channels, 3, 2, relu=True),
                )
            transition_layers.append(layer)
        return nn.ModuleList(transition_layers)

    def _make_stage(self, layer_config, num_inchannels, multi_scale_output=True):
        num_modules = layer_config["NUM_MODULES"]
        modules = []
        for i in range(num_modules):
            modules.append(
                HighResolutionModule(
                    layer_config["NUM_BRANCHES"],
                    blocks_dict[layer_config["BLOCK"]],
                    layer_config["NUM_BLOCKS"],
                    num_inchannels,
                    layer_config["NUM_CHANNELS"],
                    multi_scale_output or i < num_modules - 1,
                )
            )
            num_inchannels = modules[-1].get_num_inchannels()
        return nn.Sequential(*modules), num_inchannels

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        y_list = [self.layer1(x)]
        for i in (2, 3, 4):
            transition = getattr(self, "transition%d" % (i - 1))
            # A branch with a transition layer is computed from the last branch of the stage before.
            x_list = [
                y_list[j] if transition[j] is None else transition[j](y_list[-1])
                for j in range(getattr(self, "stage%d_cfg" % i).NUM_BRANCHES)
            ]
            y_list = getattr(self, "stage%d" % i)(x_list)
        assert len(self._out_features) == len(y_list)
        return dict(zip(self._out_features, y_list))


@BACKBONE_REGISTRY.register()
def build_pose_hrnet_backbone(cfg, input_shape: ShapeSpec):
    return PoseHigherResolutionNet(cfg)
