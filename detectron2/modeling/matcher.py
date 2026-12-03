# Copyright (c) Facebook, Inc. and its affiliates.
from typing import List
import torch

from detectron2.layers.wrappers import nonzero_tuple


class Matcher:
    """Assigns each prediction (column of an M x N quality matrix) the ground truth (row)
    it matches best, and labels the match by the interval its quality falls in."""

    def __init__(
        self, thresholds: List[float], labels: List[int], allow_low_quality_matches: bool = False
    ):
        """thresholds, ascending and positive, cut [-inf, inf] into len(labels) intervals;
        labels gives each interval -1 (ignore), 0 (negative) or 1 (positive)."""
        thresholds = thresholds[:]
        assert thresholds[0] > 0
        thresholds.insert(0, -float("inf"))
        thresholds.append(float("inf"))
        assert all([low <= high for (low, high) in zip(thresholds[:-1], thresholds[1:])])
        assert all([l in [-1, 0, 1] for l in labels])
        assert len(labels) == len(thresholds) - 1
        self.thresholds = thresholds
        self.labels = labels
        self.allow_low_quality_matches = allow_low_quality_matches

    def __call__(self, match_quality_matrix):
        """Returns (matches, match_labels), both of length N: the int64 row index of the best
        ground truth and the int8 label of the match."""
        assert match_quality_matrix.dim() == 2
        if match_quality_matrix.numel() == 0:
            # Without ground truth every prediction gets the lowest interval's label.
            n = match_quality_matrix.size(1)
            return (
                match_quality_matrix.new_full((n,), 0, dtype=torch.int64),
                match_quality_matrix.new_full((n,), self.labels[0], dtype=torch.int8),
            )

        assert torch.all(match_quality_matrix >= 0)

        matched_vals, matches = match_quality_matrix.max(dim=0)
        match_labels = matches.new_full(matches.size(), 1, dtype=torch.int8)
        for label, low, high in zip(self.labels, self.thresholds[:-1], self.thresholds[1:]):
            match_labels[(matched_vals >= low) & (matched_vals < high)] = label

        if self.allow_low_quality_matches:
            self.set_low_quality_matches_(match_labels, match_quality_matrix)
        return matches, match_labels

    def set_low_quality_matches_(self, match_labels, match_quality_matrix):
        """Marks as positive, in place, every prediction that some ground truth has no
        better match than (ties included); the matched index stays the prediction's best."""
        best_per_gt, _ = match_quality_matrix.max(dim=1)
        _, pred_inds = nonzero_tuple(match_quality_matrix == best_per_gt[:, None])
        match_labels[pred_inds] = 1
