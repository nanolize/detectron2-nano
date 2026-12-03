# Copyright (c) Facebook, Inc. and its affiliates.
import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config.config import CfgNode
from detectron2.layers.wrappers import Conv2d
from detectron2.utils.registry import Registry

from ..utils import initialize_module_params

ROI_DENSEPOSE_HEAD_REGISTRY = Registry("ROI_DENSEPOSE_HEAD")


class _StackedConvsHead(nn.Module):
    """Head that ends in `n_stacked_convs` conv + ReLU layers named body_conv_fcn1, 2, ..."""

    def _add_stacked_convs(self, cfg: CfgNode, input_channels: int, make_layer):
        hidden_dim = cfg.MODEL.ROI_DENSEPOSE_HEAD.CONV_HEAD_DIM
        kernel_size = cfg.MODEL.ROI_DENSEPOSE_HEAD.CONV_HEAD_KERNEL
        self.n_stacked_convs = cfg.MODEL.ROI_DENSEPOSE_HEAD.NUM_STACKED_CONVS
        n_channels = input_channels
        for i in range(self.n_stacked_convs):
            layer = make_layer(n_channels, hidden_dim, kernel_size, kernel_size // 2)
            self.add_module(self._get_layer_name(i), layer)
            n_channels = hidden_dim
        return n_channels, hidden_dim

    def _forward_stacked_convs(self, x):
        for i in range(self.n_stacked_convs):
            x = F.relu(getattr(self, self._get_layer_name(i))(x))
        return x

    def _get_layer_name(self, i: int):
        return "body_conv_fcn{}".format(i + 1)


@ROI_DENSEPOSE_HEAD_REGISTRY.register()
class DensePoseV1ConvXHead(_StackedConvsHead):
    def __init__(self, cfg: CfgNode, input_channels: int):
        super().__init__()
        self.n_out_channels, _ = self._add_stacked_convs(
            cfg,
            input_channels,
            lambda n_in, n_out, kernel_size, pad: Conv2d(
                n_in, n_out, kernel_size, stride=1, padding=pad
            ),
        )
        initialize_module_params(self)

    def forward(self, features: torch.Tensor):
        return self._forward_stacked_convs(features)


@ROI_DENSEPOSE_HEAD_REGISTRY.register()
class DensePoseDeepLabHead(_StackedConvsHead):
    """DensePose head with the ASPP module of DeepLabV3 (https://arxiv.org/abs/1706.05587)."""

    def __init__(self, cfg: CfgNode, input_channels: int):
        super().__init__()
        norm = cfg.MODEL.ROI_DENSEPOSE_HEAD.DEEPLAB.NORM
        self.use_nonlocal = cfg.MODEL.ROI_DENSEPOSE_HEAD.DEEPLAB.NONLOCAL_ON
        self.ASPP = ASPP(input_channels, [6, 12, 56], input_channels)
        if self.use_nonlocal:
            self.NLBlock = NONLocalBlock2D(input_channels, bn_layer=True)

        def make_layer(n_in, n_out, kernel_size, pad):
            layer = Conv2d(
                n_in,
                n_out,
                kernel_size,
                stride=1,
                padding=pad,
                bias=not norm,
                norm=nn.GroupNorm(32, n_out) if norm == "GN" else None,
            )
            weight_init.c2_msra_fill(layer)
            return layer

        _, self.n_out_channels = self._add_stacked_convs(cfg, input_channels, make_layer)

    def forward(self, features):
        x = self.ASPP(features)
        if self.use_nonlocal:
            x = self.NLBlock(x)
        return self._forward_stacked_convs(x)


def _conv_gn_relu(in_channels, out_channels, kernel_size, **kwargs):
    return [
        nn.Conv2d(in_channels, out_channels, kernel_size, bias=False, **kwargs),
        nn.GroupNorm(32, out_channels),
        nn.ReLU(),
    ]


class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(nn.AdaptiveAvgPool2d(1), *_conv_gn_relu(in_channels, out_channels, 1))

    def forward(self, x):
        return F.interpolate(
            super().forward(x), size=x.shape[-2:], mode="bilinear", align_corners=False
        )


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling, as in torchvision's DeepLabV3, with GroupNorm."""

    def __init__(self, in_channels, atrous_rates, out_channels):
        super().__init__()
        modules = [nn.Sequential(*_conv_gn_relu(in_channels, out_channels, 1))]
        for rate in tuple(atrous_rates):
            modules.append(
                nn.Sequential(
                    *_conv_gn_relu(in_channels, out_channels, 3, padding=rate, dilation=rate)
                )
            )
        modules.append(ASPPPooling(in_channels, out_channels))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(modules) * out_channels, out_channels, 1, bias=False), nn.ReLU()
        )

    def forward(self, x):
        return self.project(torch.cat([conv(x) for conv in self.convs], dim=1))


class NONLocalBlock2D(nn.Module):
    """Embedded Gaussian non-local block (https://arxiv.org/abs/1711.07971) for [N, C, H, W]."""

    def __init__(self, in_channels, inter_channels=None, sub_sample=True, bn_layer=True):
        super().__init__()
        self.sub_sample = sub_sample
        self.in_channels = in_channels
        if inter_channels is None:
            inter_channels = max(in_channels // 2, 1)
        self.inter_channels = inter_channels

        self.g = nn.Conv2d(in_channels, inter_channels, kernel_size=1)
        # W starts at zero, so that the block starts as the identity.
        if bn_layer:
            self.W = nn.Sequential(
                nn.Conv2d(inter_channels, in_channels, kernel_size=1),
                nn.GroupNorm(32, in_channels),
            )
            zero_init = self.W[1]
        else:
            self.W = zero_init = nn.Conv2d(inter_channels, in_channels, kernel_size=1)
        nn.init.constant_(zero_init.weight, 0)
        nn.init.constant_(zero_init.bias, 0)
        self.theta = nn.Conv2d(in_channels, inter_channels, kernel_size=1)
        self.phi = nn.Conv2d(in_channels, inter_channels, kernel_size=1)
        if sub_sample:
            max_pool_layer = nn.MaxPool2d(kernel_size=(2, 2))
            self.g = nn.Sequential(self.g, max_pool_layer)
            self.phi = nn.Sequential(self.phi, max_pool_layer)

    def forward(self, x):
        batch_size = x.size(0)
        g_x = self.g(x).view(batch_size, self.inter_channels, -1).permute(0, 2, 1)
        theta_x = self.theta(x).view(batch_size, self.inter_channels, -1).permute(0, 2, 1)
        phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)
        attention = F.softmax(torch.matmul(theta_x, phi_x), dim=-1)
        y = torch.matmul(attention, g_x).permute(0, 2, 1).contiguous()
        y = y.view(batch_size, self.inter_channels, *x.size()[2:])
        return self.W(y) + x
