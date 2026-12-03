# Copyright (c) Facebook, Inc. and its affiliates.
import fvcore.nn.weight_init as weight_init
import torch.nn.functional as F

from detectron2.layers import CNNBlockBase, Conv2d, get_norm
from detectron2.modeling import BACKBONE_REGISTRY
from detectron2.modeling.backbone.resnet import (
    BasicStem,
    BottleneckBlock,
    DeformBottleneckBlock,
    ResNet,
)


class DeepLabStem(CNNBlockBase):
    def __init__(self, in_channels=3, out_channels=128, norm="BN"):
        super().__init__(in_channels, out_channels, 4)
        self.in_channels = in_channels
        mid = out_channels // 2
        plan = [(in_channels, mid, 2), (mid, mid, 1), (mid, out_channels, 1)]
        self.conv1, self.conv2, self.conv3 = (
            Conv2d(
                cin, cout, kernel_size=3, stride=s, padding=1, bias=False, norm=get_norm(norm, cout)
            )
            for cin, cout, s in plan
        )
        for conv in (self.conv1, self.conv2, self.conv3):
            weight_init.c2_msra_fill(conv)

    def forward(self, x):
        for conv in (self.conv1, self.conv2, self.conv3):
            x = F.relu_(conv(x))
        return F.max_pool2d(x, kernel_size=3, stride=2, padding=1)


@BACKBONE_REGISTRY.register()
def build_resnet_deeplab_backbone(cfg, input_shape):
    r = cfg.MODEL.RESNETS
    stems = {"basic": BasicStem, "deeplab": DeepLabStem}
    if r.STEM_TYPE not in stems:
        raise ValueError("Unknown stem type: {}".format(r.STEM_TYPE))
    stem = stems[r.STEM_TYPE](
        in_channels=input_shape.channels, out_channels=r.STEM_OUT_CHANNELS, norm=r.NORM
    )

    dilations = {4: r.RES4_DILATION, 5: r.RES5_DILATION}
    assert dilations[4] in {1, 2}, "res4_dilation cannot be {}.".format(dilations[4])
    assert dilations[5] in {1, 2, 4}, "res5_dilation cannot be {}.".format(dilations[5])
    if dilations[4] == 2:
        assert dilations[5] == 4

    num_blocks = {50: [3, 4, 6, 3], 101: [3, 4, 23, 3], 152: [3, 8, 36, 3]}[r.DEPTH]
    bottleneck_channels = r.NUM_GROUPS * r.WIDTH_PER_GROUP
    in_channels, out_channels = r.STEM_OUT_CHANNELS, r.RES2_OUT_CHANNELS
    # Stages after the last requested output are not built.
    last_stage = max({"res2": 2, "res3": 3, "res4": 4, "res5": 5}[f] for f in r.OUT_FEATURES)
    stages = []
    for idx, stage in enumerate(range(2, last_stage + 1)):
        dilation = dilations.get(stage, 1)
        kwargs = dict(
            num_blocks=num_blocks[idx],
            stride_per_block=[1 if idx == 0 or dilation > 1 else 2] + [1] * (num_blocks[idx] - 1),
            in_channels=in_channels,
            out_channels=out_channels,
            norm=r.NORM,
            bottleneck_channels=bottleneck_channels,
            stride_in_1x1=r.STRIDE_IN_1X1,
            num_groups=r.NUM_GROUPS,
            block_class=BottleneckBlock,
        )
        if stage == 5:
            kwargs["dilation_per_block"] = [dilation * g for g in r.RES5_MULTI_GRID]
        else:
            kwargs["dilation"] = dilation
        if r.DEFORM_ON_PER_STAGE[idx]:
            kwargs.update(
                block_class=DeformBottleneckBlock,
                deform_modulated=r.DEFORM_MODULATED,
                deform_num_groups=r.DEFORM_NUM_GROUPS,
            )
        stages.append(ResNet.make_stage(**kwargs))
        in_channels, out_channels = out_channels, out_channels * 2
        bottleneck_channels *= 2
    return ResNet(stem, stages, out_features=r.OUT_FEATURES).freeze(cfg.MODEL.BACKBONE.FREEZE_AT)
