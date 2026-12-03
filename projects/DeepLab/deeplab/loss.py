# Copyright (c) Facebook, Inc. and its affiliates.
import torch
from torch import nn


class DeepLabCE(nn.Module):
    """Cross entropy averaged over the `top_k_percent_pixels` (a fraction in [0, 1]) hardest pixels."""

    def __init__(self, ignore_label=-1, top_k_percent_pixels=1.0, weight=None):
        super().__init__()
        self.top_k_percent_pixels = top_k_percent_pixels
        self.ignore_label = ignore_label
        self.criterion = nn.CrossEntropyLoss(
            weight=weight, ignore_index=ignore_label, reduction="none"
        )

    def forward(self, logits, labels, weights=None):
        losses = self.criterion(logits, labels)
        if weights is not None:
            losses = losses * weights
        losses = losses.contiguous().view(-1)
        if self.top_k_percent_pixels == 1.0:
            return losses.mean()
        return torch.topk(losses, int(self.top_k_percent_pixels * losses.numel()))[0].mean()
