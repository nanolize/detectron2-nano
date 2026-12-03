# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Dict
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.layers import ShapeSpec, cat
from detectron2.modeling.meta_arch.semantic_seg import SEM_SEG_HEADS_REGISTRY

from .point_features import (
    get_uncertain_point_coords_on_grid,
    get_uncertain_point_coords_with_randomness,
    point_sample,
    scatter_point_logits,
)
from .point_head import build_point_head


def calculate_uncertainty(sem_seg_logits):
    """Maps (N, C, ...) logits to (N, 1, ...) scores: second highest logit minus the highest."""
    top2_scores = torch.topk(sem_seg_logits, k=2, dim=1)[0]
    return (top2_scores[:, 1] - top2_scores[:, 0]).unsqueeze(1)


@SEM_SEG_HEADS_REGISTRY.register()
class PointRendSemSegHead(nn.Module):
    """The head POINT_HEAD.COARSE_SEM_SEG_HEAD_NAME refined by the point head POINT_HEAD.NAME."""

    def __init__(self, cfg, input_shape: Dict[str, ShapeSpec]):
        super().__init__()
        self.ignore_value = cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE
        self.coarse_sem_seg_head = SEM_SEG_HEADS_REGISTRY.get(
            cfg.MODEL.POINT_HEAD.COARSE_SEM_SEG_HEAD_NAME
        )(cfg, input_shape)
        self._init_point_head(cfg, input_shape)

    def _init_point_head(self, cfg, input_shape: Dict[str, ShapeSpec]):
        head = cfg.MODEL.POINT_HEAD
        assert cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES == head.NUM_CLASSES
        self.in_features = head.IN_FEATURES
        self.train_num_points = head.TRAIN_NUM_POINTS
        self.oversample_ratio = head.OVERSAMPLE_RATIO
        self.importance_sample_ratio = head.IMPORTANCE_SAMPLE_RATIO
        self.subdivision_steps = head.SUBDIVISION_STEPS
        self.subdivision_num_points = head.SUBDIVISION_NUM_POINTS

        in_channels = int(sum(input_shape[f].channels for f in self.in_features))
        self.point_head = build_point_head(cfg, ShapeSpec(channels=in_channels, width=1, height=1))

    def _point_logits(self, features, coarse_logits, point_coords, dim):
        fine_grained_features = cat(
            [point_sample(features[f], point_coords, align_corners=False) for f in self.in_features],
            dim=dim,
        )
        coarse_features = point_sample(coarse_logits, point_coords, align_corners=False)
        return self.point_head(fine_grained_features, coarse_features)

    def forward(self, features, targets=None):
        coarse_sem_seg_logits = self.coarse_sem_seg_head.layers(features)

        if self.training:
            losses = self.coarse_sem_seg_head.losses(coarse_sem_seg_logits, targets)
            with torch.no_grad():
                point_coords = get_uncertain_point_coords_with_randomness(
                    coarse_sem_seg_logits,
                    calculate_uncertainty,
                    self.train_num_points,
                    self.oversample_ratio,
                    self.importance_sample_ratio,
                )
            point_logits = self._point_logits(features, coarse_sem_seg_logits, point_coords, 1)
            point_targets = point_sample(
                targets.unsqueeze(1).to(torch.float), point_coords, mode="nearest", align_corners=False
            )
            losses["loss_sem_seg_point"] = F.cross_entropy(
                point_logits,
                point_targets.squeeze(1).to(torch.long),
                reduction="mean",
                ignore_index=self.ignore_value,
            )
            return None, losses

        sem_seg_logits = coarse_sem_seg_logits.clone()
        for _ in range(self.subdivision_steps):
            sem_seg_logits = F.interpolate(
                sem_seg_logits, scale_factor=2, mode="bilinear", align_corners=False
            )
            point_indices, point_coords = get_uncertain_point_coords_on_grid(
                calculate_uncertainty(sem_seg_logits), self.subdivision_num_points
            )
            # Concatenated along dim 0, which is right for a single input feature only.
            point_logits = self._point_logits(features, coarse_sem_seg_logits, point_coords, 0)
            sem_seg_logits = scatter_point_logits(sem_seg_logits, point_indices, point_logits)
        return sem_seg_logits, {}
