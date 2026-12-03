# Copyright (c) Facebook, Inc. and its affiliates.
import torch

from detectron2.layers.wrappers import nonzero_tuple

__all__ = ["subsample_labels"]


def subsample_labels(
    labels: torch.Tensor, num_samples: int, positive_fraction: float, bg_label: int
):
    """Returns (pos_idx, neg_idx): random indices of up to num_samples * positive_fraction
    labels that are neither -1 (ignored) nor bg_label, and of bg_label ones that fill the rest
    of num_samples as far as there are any."""
    positive = nonzero_tuple((labels != -1) & (labels != bg_label))[0]
    negative = nonzero_tuple(labels == bg_label)[0]

    num_pos = min(positive.numel(), int(num_samples * positive_fraction))
    num_neg = min(negative.numel(), num_samples - num_pos)

    # Both permutations are drawn before either is used, so the random stream is fixed.
    perm1 = torch.randperm(positive.numel(), device=positive.device)[:num_pos]
    perm2 = torch.randperm(negative.numel(), device=negative.device)[:num_neg]
    return positive[perm1], negative[perm2]
