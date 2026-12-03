# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
from typing import Any, List

from detectron2.modeling.roi_heads.mask_head import (
    ROI_MASK_HEAD_REGISTRY,
    MaskRCNNConvUpsampleHead,
    mask_rcnn_inference,
)
from detectron2.projects.point_rend import ImplicitPointRendMaskHead
from detectron2.projects.point_rend.point_features import point_sample
from detectron2.projects.point_rend.point_head import roi_mask_point_loss
from detectron2.structures import Instances

from .point_utils import get_point_coords_from_point_annotation

__all__ = [
    "ImplicitPointRendPointSupHead",
    "MaskRCNNConvUpsamplePointSupHead",
]


@ROI_MASK_HEAD_REGISTRY.register()
class MaskRCNNConvUpsamplePointSupHead(MaskRCNNConvUpsampleHead):
    """MaskRCNNConvUpsampleHead trained on point annotations instead of masks."""

    def forward(self, x, instances: List[Instances]) -> Any:
        x = self.layers(x)
        if not self.training:
            mask_rcnn_inference(x, instances)
            return instances

        N, C, H, W = x.shape
        assert H == W
        assert N == sum(len(x.proposal_boxes) for x in instances)
        if N == 0:
            return {"loss_mask": x.sum() * 0}

        point_coords, point_labels = get_point_coords_from_point_annotation(instances)
        mask_logits = point_sample(x, point_coords, align_corners=False)
        return {"loss_mask": roi_mask_point_loss(mask_logits, instances, point_labels)}


@ROI_MASK_HEAD_REGISTRY.register()
class ImplicitPointRendPointSupHead(ImplicitPointRendMaskHead):
    def _uniform_sample_train_points(self, instances):
        assert self.training
        return get_point_coords_from_point_annotation(instances)
