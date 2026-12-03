# Copyright (c) Facebook, Inc. and its affiliates.
from dataclasses import dataclass
from typing import Iterable, List, Optional
import torch
from torch.nn import functional as F

from detectron2.config.config import CfgNode
from detectron2.structures.instances import Instances

from .utils import resample_data


@dataclass
class DataForMaskLoss:
    # labels [K, S, S] and raw scores [K, C, S, S] of the proposals of all images
    masks_gt: Optional[torch.Tensor] = None
    masks_est: Optional[torch.Tensor] = None


def extract_data_for_mask_loss_from_matches(
    proposals_targets: Iterable[Instances], estimated_segm: torch.Tensor
) -> DataForMaskLoss:
    """Both fields of the result stay None when there are no proposals."""
    assert estimated_segm.shape[2] == estimated_segm.shape[3], (
        f"Expected estimated segmentation to have a square shape, "
        f"but the actual shape is {estimated_segm.shape[2:]}"
    )
    mask_size = estimated_segm.shape[2]
    num_proposals = sum(inst.proposal_boxes.tensor.size(0) for inst in proposals_targets)
    num_estimated = estimated_segm.shape[0]
    assert (
        num_proposals == num_estimated
    ), "The number of proposals {} must be equal to the number of estimates {}".format(
        num_proposals, num_estimated
    )
    masks_gt = [
        inst.gt_masks.crop_and_resize(inst.proposal_boxes.tensor, mask_size).to(
            device=estimated_segm.device
        )
        for inst in proposals_targets
        if inst.proposal_boxes.tensor.size(0)
    ]
    if not masks_gt:
        return DataForMaskLoss()
    return DataForMaskLoss(masks_gt=torch.cat(masks_gt, dim=0), masks_est=estimated_segm)


class _CoarseSegmLoss:
    def fake_value(self, densepose_predictor_outputs) -> torch.Tensor:
        """Zero that depends on the outputs, as distributed training needs."""
        return densepose_predictor_outputs.coarse_segm.sum() * 0


class MaskLoss(_CoarseSegmLoss):
    """Coarse segmentation loss from the gt masks of the instances."""

    def __call__(self, proposals_with_gt: List[Instances], densepose_predictor_outputs):
        if not len(proposals_with_gt):
            return self.fake_value(densepose_predictor_outputs)
        with torch.no_grad():
            mask_loss_data = extract_data_for_mask_loss_from_matches(
                proposals_with_gt, densepose_predictor_outputs.coarse_segm
            )
        if (mask_loss_data.masks_gt is None) or (mask_loss_data.masks_est is None):
            return self.fake_value(densepose_predictor_outputs)
        return F.cross_entropy(mask_loss_data.masks_est, mask_loss_data.masks_gt.long())


class SegmentationLoss(_CoarseSegmLoss):
    """Coarse segmentation loss from the DensePose segmentation of the gt boxes."""

    def __init__(self, cfg: CfgNode):
        self.heatmap_size = cfg.MODEL.ROI_DENSEPOSE_HEAD.HEATMAP_SIZE
        self.n_segm_chan = cfg.MODEL.ROI_DENSEPOSE_HEAD.NUM_COARSE_SEGM_CHANNELS

    def __call__(self, proposals_with_gt, densepose_predictor_outputs, packed_annotations):
        if packed_annotations.coarse_segm_gt is None:
            return self.fake_value(densepose_predictor_outputs)
        coarse_segm_est = densepose_predictor_outputs.coarse_segm[packed_annotations.bbox_indices]
        with torch.no_grad():
            coarse_segm_gt = resample_data(
                packed_annotations.coarse_segm_gt.unsqueeze(1),
                packed_annotations.bbox_xywh_gt,
                packed_annotations.bbox_xywh_est,
                self.heatmap_size,
                self.heatmap_size,
                mode="nearest",
                padding_mode="zeros",
            ).squeeze(1)
        if self.n_segm_chan == 2:
            coarse_segm_gt = coarse_segm_gt > 0
        return F.cross_entropy(coarse_segm_est, coarse_segm_gt.long())


class MaskOrSegmentationLoss(_CoarseSegmLoss):
    """MaskLoss if MODEL.ROI_DENSEPOSE_HEAD.COARSE_SEGM_TRAINED_BY_MASKS, else SegmentationLoss."""

    def __init__(self, cfg: CfgNode):
        self.segm_trained_by_masks = cfg.MODEL.ROI_DENSEPOSE_HEAD.COARSE_SEGM_TRAINED_BY_MASKS
        if self.segm_trained_by_masks:
            self.mask_loss = MaskLoss()
        self.segm_loss = SegmentationLoss(cfg)

    def __call__(self, proposals_with_gt, densepose_predictor_outputs, packed_annotations):
        if self.segm_trained_by_masks:
            return self.mask_loss(proposals_with_gt, densepose_predictor_outputs)
        return self.segm_loss(proposals_with_gt, densepose_predictor_outputs, packed_annotations)
