# Copyright (c) Facebook, Inc. and its affiliates.
import fvcore.nn.weight_init as weight_init
import torch
import torch.nn.functional as F

from detectron2.layers import Conv2d, FrozenBatchNorm2d, get_norm
from detectron2.modeling import BACKBONE_REGISTRY
from detectron2.modeling.backbone.resnet import (
    ResNet,
    ResNetBlockBase,
    BasicStem,
    BottleneckBlock,
    DeformBottleneckBlock,
)

from .trident_conv import TridentConv

__all__ = ["TridentBottleneckBlock", "make_trident_stage", "build_trident_resnet_backbone"]


class TridentBottleneckBlock(ResNetBlockBase):
    def __init__(
        self,
        in_channels,
        out_channels,
        *,
        bottleneck_channels,
        stride=1,
        num_groups=1,
        norm="BN",
        stride_in_1x1=False,
        num_branch=3,
        dilations=(1, 2, 3),
        concat_output=False,
        test_branch_idx=-1,
    ):
        """`concat_output` concatenates the outputs of the branches: for the last trident block."""
        super().__init__(in_channels, out_channels, stride)

        assert num_branch == len(dilations)

        self.num_branch = num_branch
        self.concat_output = concat_output
        self.test_branch_idx = test_branch_idx

        self.shortcut = None
        if in_channels != out_channels:
            self.shortcut = Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False,
                norm=get_norm(norm, out_channels),
            )

        stride_1x1, stride_3x3 = (stride, 1) if stride_in_1x1 else (1, stride)
        self.conv1 = Conv2d(
            in_channels,
            bottleneck_channels,
            kernel_size=1,
            stride=stride_1x1,
            bias=False,
            norm=get_norm(norm, bottleneck_channels),
        )
        self.conv2 = TridentConv(
            bottleneck_channels,
            bottleneck_channels,
            kernel_size=3,
            stride=stride_3x3,
            paddings=dilations,
            bias=False,
            groups=num_groups,
            dilations=dilations,
            num_branch=num_branch,
            test_branch_idx=test_branch_idx,
            norm=get_norm(norm, bottleneck_channels),
        )
        self.conv3 = Conv2d(
            bottleneck_channels,
            out_channels,
            kernel_size=1,
            bias=False,
            norm=get_norm(norm, out_channels),
        )

        for layer in [self.conv1, self.conv2, self.conv3, self.shortcut]:
            if layer is not None:
                weight_init.c2_msra_fill(layer)

    def forward(self, x):
        """Takes a tensor or a list of one tensor per branch; returns a list unless concat_output."""
        num_branch = self.num_branch if self.training or self.test_branch_idx == -1 else 1
        if not isinstance(x, list):
            x = [x] * num_branch
        out = [F.relu_(self.conv1(b)) for b in x]
        out = [F.relu_(b) for b in self.conv2(out)]
        out = [self.conv3(b) for b in out]

        shortcut = x if self.shortcut is None else [self.shortcut(b) for b in x]
        out = [F.relu_(out_b + shortcut_b) for out_b, shortcut_b in zip(out, shortcut)]
        if self.concat_output:
            out = torch.cat(out)
        return out


def make_trident_stage(block_class, num_blocks, **kwargs):
    kwargs["concat_output_per_block"] = [False] * (num_blocks - 1) + [True]
    return ResNet.make_stage(block_class, num_blocks, **kwargs)


@BACKBONE_REGISTRY.register()
def build_trident_resnet_backbone(cfg, input_shape):
    r = cfg.MODEL.RESNETS
    trident = cfg.MODEL.TRIDENT
    stem = BasicStem(
        in_channels=input_shape.channels, out_channels=r.STEM_OUT_CHANNELS, norm=r.NORM
    )
    freeze_at = cfg.MODEL.BACKBONE.FREEZE_AT
    if freeze_at >= 1:
        for p in stem.parameters():
            p.requires_grad = False
        stem = FrozenBatchNorm2d.convert_frozen_batchnorm(stem)

    assert r.RES5_DILATION in {1, 2}, "res5_dilation cannot be {}.".format(r.RES5_DILATION)

    num_blocks = {50: [3, 4, 6, 3], 101: [3, 4, 23, 3], 152: [3, 8, 36, 3]}[r.DEPTH]
    stage_index = {"res2": 2, "res3": 3, "res4": 4, "res5": 5}
    last_stage = max(stage_index[f] for f in r.OUT_FEATURES)
    trident_stage = stage_index[trident.TRIDENT_STAGE]
    bottleneck_channels = r.NUM_GROUPS * r.WIDTH_PER_GROUP
    in_channels, out_channels = r.STEM_OUT_CHANNELS, r.RES2_OUT_CHANNELS

    stages = []
    for idx, stage in enumerate(range(2, last_stage + 1)):
        dilation = r.RES5_DILATION if stage == 5 else 1
        first_stride = 1 if idx == 0 or (stage == 5 and dilation == 2) else 2
        kwargs = dict(
            num_blocks=num_blocks[idx],
            stride_per_block=[first_stride] + [1] * (num_blocks[idx] - 1),
            in_channels=in_channels,
            bottleneck_channels=bottleneck_channels,
            out_channels=out_channels,
            num_groups=r.NUM_GROUPS,
            norm=r.NORM,
            stride_in_1x1=r.STRIDE_IN_1X1,
        )
        if stage == trident_stage:
            assert not r.DEFORM_ON_PER_STAGE[
                idx
            ], "Not support deformable conv in Trident blocks yet."
            blocks = make_trident_stage(
                block_class=TridentBottleneckBlock,
                num_branch=trident.NUM_BRANCH,
                dilations=trident.BRANCH_DILATIONS,
                test_branch_idx=trident.TEST_BRANCH_IDX,
                **kwargs,
            )
        elif r.DEFORM_ON_PER_STAGE[idx]:
            blocks = ResNet.make_stage(
                block_class=DeformBottleneckBlock,
                dilation=dilation,
                deform_modulated=r.DEFORM_MODULATED,
                deform_num_groups=r.DEFORM_NUM_GROUPS,
                **kwargs,
            )
        else:
            blocks = ResNet.make_stage(block_class=BottleneckBlock, dilation=dilation, **kwargs)
        in_channels, out_channels = out_channels, out_channels * 2
        bottleneck_channels *= 2

        if freeze_at >= stage:
            for block in blocks:
                block.freeze()
        stages.append(blocks)
    return ResNet(stem, stages, out_features=r.OUT_FEATURES)
