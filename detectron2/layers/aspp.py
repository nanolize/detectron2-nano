from copy import deepcopy
import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from .batch_norm import get_norm
from .blocks import DepthwiseSeparableConv2d
from .wrappers import Conv2d


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling (ASPP)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        dilations,
        *,
        norm,
        activation,
        pool_kernel_size=None,
        dropout: float = 0.0,
        use_depthwise_separable_conv=False,
    ):
        """
        Args:
            dilations (list): the 3 dilations of the atrous convolutions.
            norm (str or callable): see get_norm; not applied after the image pooling.
            pool_kernel_size (tuple, list): (kh, kw) of the average pooling of the image pooling
                branch, which has to divide the input size of forward(). None pools globally.
            use_depthwise_separable_conv (bool): for the 3x3 convolutions.
        """
        super().__init__()
        assert len(dilations) == 3, "ASPP expects 3 dilations, got {}".format(len(dilations))
        self.pool_kernel_size = pool_kernel_size
        self.dropout = dropout
        use_bias = norm == ""

        def conv(channels, **kwargs):
            layer = Conv2d(
                channels,
                out_channels,
                bias=use_bias,
                norm=get_norm(norm, out_channels),
                activation=deepcopy(activation),
                **kwargs,
            )
            weight_init.c2_xavier_fill(layer)
            return layer

        self.convs = nn.ModuleList([conv(in_channels, kernel_size=1)])
        for dilation in dilations:
            if use_depthwise_separable_conv:
                self.convs.append(
                    DepthwiseSeparableConv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        norm1=norm,
                        activation1=deepcopy(activation),
                        norm2=norm,
                        activation2=deepcopy(activation),
                    )
                )
            else:
                self.convs.append(
                    conv(in_channels, kernel_size=3, padding=dilation, dilation=dilation)
                )
        # No norm in the image pooling branch: its resolution is 1x1 with global pooling.
        if pool_kernel_size is None:
            pool = nn.AdaptiveAvgPool2d(1)
        else:
            pool = nn.AvgPool2d(kernel_size=pool_kernel_size, stride=1)
        pooled_conv = Conv2d(in_channels, out_channels, 1, bias=True, activation=deepcopy(activation))
        weight_init.c2_xavier_fill(pooled_conv)
        self.convs.append(nn.Sequential(pool, pooled_conv))

        self.project = conv(5 * out_channels, kernel_size=1)

    def forward(self, x):
        size = x.shape[-2:]
        if self.pool_kernel_size is not None:
            if size[0] % self.pool_kernel_size[0] or size[1] % self.pool_kernel_size[1]:
                raise ValueError(
                    "`pool_kernel_size` must be divisible by the shape of inputs. "
                    "Input size: {} `pool_kernel_size`: {}".format(size, self.pool_kernel_size)
                )
        res = [conv(x) for conv in self.convs]
        res[-1] = F.interpolate(res[-1], size=size, mode="bilinear", align_corners=False)
        res = self.project(torch.cat(res, dim=1))
        if self.dropout > 0:
            res = F.dropout(res, self.dropout, training=self.training)
        return res
