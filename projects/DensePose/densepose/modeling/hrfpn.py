# Copyright (c) Facebook, Inc. and its affiliates.
"""
MIT License
Copyright (c) 2019 Microsoft
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from detectron2.layers.shape_spec import ShapeSpec
from detectron2.modeling.backbone.backbone import Backbone
from detectron2.modeling.backbone.build import BACKBONE_REGISTRY

from .hrnet import build_pose_hrnet_backbone


class HRFPN(Backbone):
    """
    High Resolution Feature Pyramids (https://arxiv.org/abs/1904.04514), adapted from
    mmdetection: turns the `in_features` of the HRNet `bottom_up`, which have `in_channels`
    (a list), into `n_out_features` maps "p1", "p2", ... of `out_channels` at strides 4, 8, ...
    Unlike mmdetection, the inputs are upsampled by transposed convolutions and one strided
    convolution per output replaces reduction and pooling. `share_conv` uses one output
    convolution for all outputs.
    """

    def __init__(
        self,
        bottom_up,
        in_features,
        n_out_features,
        in_channels,
        out_channels,
        pooling="AVG",
        share_conv=False,
    ):
        super().__init__()
        assert isinstance(in_channels, list)
        self.bottom_up = bottom_up
        self.in_features = in_features
        self.n_out_features = n_out_features
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.share_conv = share_conv

        def out_conv():
            return nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if share_conv:
            self.fpn_conv = out_conv()
        else:
            self.fpn_conv = nn.ModuleList([out_conv() for _ in range(n_out_features)])
        self.interp_conv = nn.ModuleList(
            nn.Sequential(
                nn.ConvTranspose2d(
                    in_channels[i], in_channels[i], kernel_size=4, stride=2**i, bias=False
                ),
                nn.BatchNorm2d(in_channels[i]),
                nn.ReLU(inplace=True),
            )
            for i in range(len(in_features))
        )
        self.reduction_pooling_conv = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(sum(in_channels), out_channels, kernel_size=2**i, stride=2**i),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            for i in range(n_out_features)
        )
        self.pooling = F.max_pool2d if pooling == "MAX" else F.avg_pool2d

        self._out_features = ["p%d" % (i + 1) for i in range(n_out_features)]
        self._out_feature_channels = {name: out_channels for name in self._out_features}
        self._out_feature_strides = {
            name: 2 ** (i + 2) for i, name in enumerate(self._out_features)
        }

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                nn.init.constant_(m.bias, 0)

    def forward(self, inputs):
        bottom_up_features = self.bottom_up(inputs)
        assert len(bottom_up_features) == len(self.in_features)
        outs = [
            conv(bottom_up_features[f]) for conv, f in zip(self.interp_conv, self.in_features)
        ]
        height = min(o.shape[2] for o in outs)
        width = min(o.shape[3] for o in outs)
        out = torch.cat([o[:, :, :height, :width] for o in outs], dim=1)
        outs = [conv(out) for conv in self.reduction_pooling_conv]
        # Crop every level to an exact multiple of the size of the coarsest one.
        height, width = outs[-1].shape[2:]
        outputs = []
        for i, o in enumerate(outs):
            scale = 2 ** (len(outs) - 1 - i)
            o = o[:, :, : height * scale, : width * scale]
            outputs.append(self.fpn_conv(o) if self.share_conv else self.fpn_conv[i](o))
        assert len(self._out_features) == len(outputs)
        return dict(zip(self._out_features, outputs))


@BACKBONE_REGISTRY.register()
def build_hrfpn_backbone(cfg, input_shape: ShapeSpec) -> HRFPN:
    return HRFPN(
        build_pose_hrnet_backbone(cfg, input_shape),
        in_features=["p%d" % (i + 1) for i in range(cfg.MODEL.HRNET.STAGE4.NUM_BRANCHES)],
        n_out_features=len(cfg.MODEL.ROI_HEADS.IN_FEATURES),
        in_channels=cfg.MODEL.HRNET.STAGE4.NUM_CHANNELS,
        out_channels=cfg.MODEL.HRNET.HRFPN.OUT_CHANNELS,
        pooling="AVG",
        share_conv=False,
    )
