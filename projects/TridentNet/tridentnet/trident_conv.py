# Copyright (c) Facebook, Inc. and its affiliates.
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _pair

from detectron2.layers.wrappers import _NewEmptyTensorOp


class TridentConv(nn.Module):
    """A convolution whose weight is shared by branches of different padding and dilation."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        paddings=0,
        dilations=1,
        groups=1,
        num_branch=1,
        test_branch_idx=-1,
        bias=False,
        norm=None,
        activation=None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.num_branch = num_branch
        self.stride = _pair(stride)
        self.groups = groups
        self.with_bias = bias
        if isinstance(paddings, int):
            paddings = [paddings] * num_branch
        if isinstance(dilations, int):
            dilations = [dilations] * num_branch
        self.paddings = [_pair(padding) for padding in paddings]
        self.dilations = [_pair(dilation) for dilation in dilations]
        self.test_branch_idx = test_branch_idx
        self.norm = norm
        self.activation = activation

        assert len({num_branch, len(self.paddings), len(self.dilations)}) == 1

        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, *self.kernel_size)
        )
        self.bias = nn.Parameter(torch.Tensor(out_channels)) if bias else None

        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)

    def forward(self, inputs):
        """Takes and returns a list with one tensor per branch (one in single-branch inference)."""
        all_branches = self.training or self.test_branch_idx == -1
        assert len(inputs) == (self.num_branch if all_branches else 1)

        if inputs[0].numel() == 0:
            output_shape = [
                (i + 2 * p - (di * (k - 1) + 1)) // s + 1
                for i, p, di, k, s in zip(
                    inputs[0].shape[-2:], self.padding, self.dilation, self.kernel_size, self.stride
                )
            ]
            output_shape = [input[0].shape[0], self.weight.shape[0]] + output_shape
            return [_NewEmptyTensorOp.apply(input, output_shape) for input in inputs]

        if all_branches:
            branches = zip(inputs, self.paddings, self.dilations)
        else:
            idx = self.test_branch_idx
            branches = [(inputs[0], self.paddings[idx], self.dilations[idx])]
        outputs = [
            F.conv2d(x, self.weight, self.bias, self.stride, padding, dilation, self.groups)
            for x, padding, dilation in branches
        ]
        if self.norm is not None:
            outputs = [self.norm(x) for x in outputs]
        if self.activation is not None:
            outputs = [self.activation(x) for x in outputs]
        return outputs

    def extra_repr(self):
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}"
            f", kernel_size={self.kernel_size}, num_branch={self.num_branch}"
            f", test_branch_idx={self.test_branch_idx}, stride={self.stride}"
            f", paddings={self.paddings}, dilations={self.dilations}"
            f", groups={self.groups}, bias={self.with_bias}"
        )
