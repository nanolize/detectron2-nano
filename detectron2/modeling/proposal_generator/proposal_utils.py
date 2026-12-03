import math
from typing import List, Tuple, Union
import torch

from detectron2.layers.nms import batched_nms
from detectron2.layers.wrappers import cat, move_device_like
from detectron2.structures.boxes import Boxes
from detectron2.structures.instances import Instances


def _is_tracing() -> bool:
    if torch.jit.is_scripting():
        return False
    return torch.jit.is_tracing()


def _topk_per_level(
    proposals: List[torch.Tensor], logits: List[torch.Tensor], num_images: int, pre_nms_topk: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (N, K) scores, (N, K, B) boxes and (K,) level ids, K summed over levels."""
    ref = proposals[0]
    device = (
        ref.device
        if torch.jit.is_scripting()
        else ("cpu" if torch.jit.is_tracing() else ref.device)
    )
    rows = move_device_like(torch.arange(num_images, device=device), ref)[:, None]
    scores = []
    boxes = []
    levels = []
    for lvl, (boxes_l, logits_l) in enumerate(zip(proposals, logits)):
        total = logits_l.shape[1]
        if isinstance(total, torch.Tensor):  # while tracing
            k = torch.clamp(total, max=pre_nms_topk)
        else:
            k = min(total, pre_nms_topk)
        scores_l, order = logits_l.topk(k, dim=1)
        scores.append(scores_l)
        boxes.append(boxes_l[rows, order])
        levels.append(
            move_device_like(torch.full((k,), lvl, dtype=torch.int64, device=device), ref)
        )
    return cat(scores, dim=1), cat(boxes, dim=1), cat(levels, dim=0)


def find_top_rpn_proposals(
    proposals: List[torch.Tensor],
    pred_objectness_logits: List[torch.Tensor],
    image_sizes: List[Tuple[int, int]],
    nms_thresh: float,
    pre_nms_topk: int,
    post_nms_topk: int,
    min_box_size: float,
    training: bool,
):
    """
    proposals: per level (N, Hi*Wi*A, 4); pred_objectness_logits: per level (N, Hi*Wi*A).
    pre_nms_topk applies per level, post_nms_topk per image over all levels.
    Returns per image Instances with proposal_boxes and objectness_logits, best first.
    """
    all_scores, all_boxes, levels = _topk_per_level(
        proposals, pred_objectness_logits, len(image_sizes), pre_nms_topk
    )
    results: List[Instances] = []
    for i, size in enumerate(image_sizes):
        boxes = Boxes(all_boxes[i])
        scores = all_scores[i]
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
        kept = batched_nms(boxes.tensor, scores, lvl, nms_thresh)[:post_nms_topk]
        inst = Instances(size)
        inst.proposal_boxes = boxes[kept]
        inst.objectness_logits = scores[kept]
        results.append(inst)
    return results


def add_ground_truth_to_proposals(
    gt: Union[List[Instances], List[Boxes]], proposals: List[Instances]
) -> List[Instances]:
    assert gt is not None
    if len(proposals) != len(gt):
        raise ValueError("proposals and gt should have the same length as the number of images!")
    return [add_ground_truth_to_proposals_single_image(g, p) for g, p in zip(gt, proposals)]


def add_ground_truth_to_proposals_single_image(
    gt: Union[Instances, Boxes], proposals: Instances
) -> Instances:
    if isinstance(gt, Boxes):
        gt = Instances(proposals.image_size, gt_boxes=gt)
    boxes = gt.gt_boxes
    # logit of an objectness probability of (1 - 1e-10)
    p = 1.0 - 1e-10
    extra = Instances(proposals.image_size, **gt.get_fields())
    extra.proposal_boxes = boxes
    extra.objectness_logits = math.log(p / (1 - p)) * torch.ones(
        len(boxes), device=proposals.objectness_logits.device
    )
    for name in proposals.get_fields():
        assert extra.has(name), "The attribute '{}' in `proposals` does not exist in `gt`".format(
            name
        )
    # Instances.cat keeps only the fields of its first item.
    return Instances.cat([proposals, extra])
