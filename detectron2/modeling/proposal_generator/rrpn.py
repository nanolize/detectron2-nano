from typing import Dict
import torch

from detectron2.config.config import configurable
from detectron2.layers.nms import batched_nms_rotated
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.structures.instances import Instances
from detectron2.structures.rotated_boxes import RotatedBoxes

from ..box_regression import Box2BoxTransformRotated
from .build import PROPOSAL_GENERATOR_REGISTRY
from .proposal_utils import _is_tracing, _topk_per_level
from .rpn import RPN


def find_top_rrpn_proposals(
    proposals,
    pred_objectness_logits,
    image_sizes,
    nms_thresh,
    pre_nms_topk,
    post_nms_topk,
    min_box_size,
    training,
):
    """find_top_rpn_proposals for (N, Hi*Wi*A, 5) rotated boxes."""
    all_scores, all_boxes, levels = _topk_per_level(
        proposals, pred_objectness_logits, len(image_sizes), pre_nms_topk
    )
    results = []
    for size, boxes, scores in zip(image_sizes, all_boxes, all_scores):
        boxes = RotatedBoxes(boxes)
        lvl = levels
        finite = torch.isfinite(boxes.tensor).all(dim=1) & torch.isfinite(scores)
        if not finite.all():
            if training:
                raise FloatingPointError(
                    "Predicted boxes or scores contain Inf/NaN. Training has diverged."
                )
            boxes, scores, lvl = boxes[finite], scores[finite], lvl[finite]
        boxes.clip(size)
        big = boxes.nonempty(threshold=min_box_size)
        if _is_tracing() or big.sum().item() != len(boxes):
            boxes, scores, lvl = boxes[big], scores[big], lvl[big]
        kept = batched_nms_rotated(boxes.tensor, scores, lvl, nms_thresh)[:post_nms_topk]
        inst = Instances(size)
        inst.proposal_boxes = boxes[kept]
        inst.objectness_logits = scores[kept]
        results.append(inst)
    return results


@PROPOSAL_GENERATOR_REGISTRY.register()
class RRPN(RPN):
    @configurable
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.anchor_boundary_thresh >= 0:
            raise NotImplementedError(
                "anchor_boundary_thresh is a legacy option not implemented for RRPN."
            )

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        ret = super().from_config(cfg, input_shape)
        ret["box2box_transform"] = Box2BoxTransformRotated(weights=cfg.MODEL.RPN.BBOX_REG_WEIGHTS)
        return ret

    @torch.no_grad()
    def predict_proposals(self, anchors, pred_objectness_logits, pred_anchor_deltas, image_sizes):
        return find_top_rrpn_proposals(
            self._decode_proposals(anchors, pred_anchor_deltas),
            pred_objectness_logits,
            image_sizes,
            self.nms_thresh,
            self.pre_nms_topk[self.training],
            self.post_nms_topk[self.training],
            self.min_box_size,
            self.training,
        )
