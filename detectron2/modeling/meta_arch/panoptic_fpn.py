import logging
from typing import Dict, List
import torch
from torch import nn

from detectron2.config.config import configurable

from ..postprocessing import detector_postprocess, sem_seg_postprocess
from .build import META_ARCH_REGISTRY
from .rcnn import GeneralizedRCNN
from .semantic_seg import _pad_sem_seg, build_sem_seg_head

__all__ = ["PanopticFPN"]


@META_ARCH_REGISTRY.register()
class PanopticFPN(GeneralizedRCNN):
    @configurable
    def __init__(
        self,
        *,
        sem_seg_head: nn.Module,
        combine_overlap_thresh: float = 0.5,
        combine_stuff_area_thresh: float = 4096,
        combine_instances_score_thresh: float = 0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.sem_seg_head = sem_seg_head
        self.combine_overlap_thresh = combine_overlap_thresh
        self.combine_stuff_area_thresh = combine_stuff_area_thresh
        self.combine_instances_score_thresh = combine_instances_score_thresh

    @classmethod
    def from_config(cls, cfg):
        ret = super().from_config(cfg)
        panoptic = cfg.MODEL.PANOPTIC_FPN
        ret.update(
            {
                "combine_overlap_thresh": panoptic.COMBINE.OVERLAP_THRESH,
                "combine_stuff_area_thresh": panoptic.COMBINE.STUFF_AREA_LIMIT,
                "combine_instances_score_thresh": panoptic.COMBINE.INSTANCES_CONFIDENCE_THRESH,
            }
        )
        ret["sem_seg_head"] = build_sem_seg_head(cfg, ret["backbone"].output_shape())
        logger = logging.getLogger(__name__)
        if not panoptic.COMBINE.ENABLED:
            logger.warning(
                "PANOPTIC_FPN.COMBINED.ENABLED is no longer used. "
                " model.inference(do_postprocess=) should be used to toggle postprocessing."
            )
        w = panoptic.INSTANCE_LOSS_WEIGHT
        if w != 1.0:
            logger.warning(
                "PANOPTIC_FPN.INSTANCE_LOSS_WEIGHT should be replaced by weights on each ROI head."
            )
            roi_heads = ret["roi_heads"]
            for module in (roi_heads.box_predictor, roi_heads.mask_head):
                old = module.loss_weight
                if isinstance(old, dict):
                    module.loss_weight = {k: v * w for k, v in old.items()}
                else:
                    module.loss_weight = old * w
        return ret

    def forward(self, batched_inputs):
        """Training needs "sem_seg" inputs; the outputs also have "sem_seg" and "panoptic_seg"."""
        if not self.training:
            return self.inference(batched_inputs)
        images = self.preprocess_image(batched_inputs)
        features = self.backbone(images.tensor)

        assert "sem_seg" in batched_inputs[0]
        _, losses = self.sem_seg_head(features, _pad_sem_seg(self, batched_inputs))

        gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
        proposals, proposal_losses = self.proposal_generator(images, features, gt_instances)
        _, detector_losses = self.roi_heads(images, features, proposals, gt_instances)

        losses.update(proposal_losses)
        losses.update(detector_losses)
        return losses

    def inference(self, batched_inputs: List[Dict[str, torch.Tensor]], do_postprocess: bool = True):
        """do_postprocess: False returns the raw (detector results, sem seg results)."""
        images = self.preprocess_image(batched_inputs)
        features = self.backbone(images.tensor)
        sem_seg_results, _ = self.sem_seg_head(features, None)
        proposals, _ = self.proposal_generator(images, features, None)
        detector_results, _ = self.roi_heads(images, features, proposals, None)
        if not do_postprocess:
            return detector_results, sem_seg_results

        processed = []
        for sem_seg, instances, inp, size in zip(
            sem_seg_results, detector_results, batched_inputs, images.image_sizes
        ):
            height = inp.get("height", size[0])
            width = inp.get("width", size[1])
            sem_seg = sem_seg_postprocess(sem_seg, size, height, width)
            instances = detector_postprocess(instances, height, width)
            panoptic = combine_semantic_and_instance_outputs(
                instances,
                sem_seg.argmax(dim=0),
                self.combine_overlap_thresh,
                self.combine_stuff_area_thresh,
                self.combine_instances_score_thresh,
            )
            processed.append({"sem_seg": sem_seg, "instances": instances, "panoptic_seg": panoptic})
        return processed


def combine_semantic_and_instance_outputs(
    instance_results,
    semantic_results,
    overlap_threshold,
    stuff_area_thresh,
    instances_score_thresh,
):
    """
    instance_results: Instances with scores, pred_classes and (N, H, W) pred_masks;
    semantic_results: (H, W) class ids, where 0 stands for all thing classes.

    Instances are placed from the highest score down to instances_score_thresh, except
    those hidden by more than overlap_threshold; then each stuff class gets what is left of
    its pixels, if at least stuff_area_thresh.

    Returns the (H, W) int32 segment ids, 0 for no segment, and the list of segment dicts.
    """
    panoptic_seg = torch.zeros_like(semantic_results, dtype=torch.int32)
    masks = instance_results.pred_masks.to(dtype=torch.bool, device=panoptic_seg.device)
    segments_info = []
    for idx in torch.argsort(-instance_results.scores):
        score = instance_results.scores[idx].item()
        if score < instances_score_thresh:
            break
        mask = masks[idx]
        area = mask.sum().item()
        if area == 0:
            continue
        overlap = (mask & (panoptic_seg > 0)).sum().item()
        if overlap * 1.0 / area > overlap_threshold:
            continue
        if overlap > 0:
            mask = mask & (panoptic_seg == 0)
        segment_id = len(segments_info) + 1
        panoptic_seg[mask] = segment_id
        segments_info.append(
            {
                "id": segment_id,
                "isthing": True,
                "score": score,
                "category_id": instance_results.pred_classes[idx].item(),
                "instance_id": idx.item(),
            }
        )

    for label in torch.unique(semantic_results).cpu().tolist():
        if label == 0:
            continue
        mask = (semantic_results == label) & (panoptic_seg == 0)
        area = mask.sum().item()
        if area < stuff_area_thresh:
            continue
        segment_id = len(segments_info) + 1
        panoptic_seg[mask] = segment_id
        segments_info.append(
            {"id": segment_id, "isthing": False, "category_id": label, "area": area}
        )
    return panoptic_seg, segments_info
