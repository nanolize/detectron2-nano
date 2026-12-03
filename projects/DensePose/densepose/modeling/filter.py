# Copyright (c) Facebook, Inc. and its affiliates.
from typing import List
import torch

from detectron2.config.config import CfgNode
from detectron2.structures.boxes import matched_pairwise_iou
from detectron2.structures.instances import Instances


class DensePoseDataFilter:
    def __init__(self, cfg: CfgNode):
        self.iou_threshold = cfg.MODEL.ROI_DENSEPOSE_HEAD.FG_IOU_THRESHOLD
        self.keep_masks = cfg.MODEL.ROI_DENSEPOSE_HEAD.COARSE_SEGM_TRAINED_BY_MASKS

    @torch.no_grad()
    def __call__(self, features: List[torch.Tensor], proposals_with_targets: List[Instances]):
        """
        Keeps the proposals that match their ground truth box above the IoU threshold and have
        a DensePose (or, when masks are trained on, a mask) target; images without such
        targets are dropped from the proposals. The features are returned unchanged.
        """
        proposals_filtered = []
        for proposals in proposals_with_targets:
            if not proposals.has("gt_densepose") and (
                not proposals.has("gt_masks") or not self.keep_masks
            ):
                continue
            iou = matched_pairwise_iou(proposals.gt_boxes, proposals.proposal_boxes)
            proposals = proposals[iou > self.iou_threshold]

            N_gt_boxes = len(proposals.gt_boxes)
            assert N_gt_boxes == len(proposals.proposal_boxes), (
                f"The number of GT boxes {N_gt_boxes} is different from the "
                f"number of proposal boxes {len(proposals.proposal_boxes)}"
            )
            gt_masks = [None] * N_gt_boxes
            if self.keep_masks and hasattr(proposals, "gt_masks"):
                gt_masks = proposals.gt_masks
            gt_densepose = [None] * N_gt_boxes
            if hasattr(proposals, "gt_densepose"):
                gt_densepose = proposals.gt_densepose
            assert len(gt_masks) == N_gt_boxes
            assert len(gt_densepose) == N_gt_boxes
            selected_indices = [
                i
                for i, (dp_target, mask_target) in enumerate(zip(gt_densepose, gt_masks))
                if (dp_target is not None) or (mask_target is not None)
            ]
            if len(selected_indices) != N_gt_boxes:
                proposals = proposals[selected_indices]
            assert len(proposals.gt_boxes) == len(proposals.proposal_boxes)
            proposals_filtered.append(proposals)
        return features, proposals_filtered
