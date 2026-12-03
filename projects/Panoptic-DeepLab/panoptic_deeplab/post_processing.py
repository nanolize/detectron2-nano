# Copyright (c) Facebook, Inc. and its affiliates.
from collections import Counter
import torch
import torch.nn.functional as F


def find_instance_center(center_heatmap, threshold=0.1, nms_kernel=3, top_k=None):
    """Returns the (y, x) of the peaks of a [1, H, W] center heatmap, as a [K, 2] tensor."""
    center_heatmap = F.threshold(center_heatmap, threshold, -1)
    pooled = F.max_pool2d(
        center_heatmap, kernel_size=nms_kernel, stride=1, padding=(nms_kernel - 1) // 2
    )
    center_heatmap[center_heatmap != pooled] = -1

    center_heatmap = center_heatmap.squeeze()
    assert len(center_heatmap.size()) == 2, "Something is wrong with center heatmap dimension."

    if top_k is None:
        return torch.nonzero(center_heatmap > 0)
    top_k_scores, _ = torch.topk(torch.flatten(center_heatmap), top_k)
    return torch.nonzero(center_heatmap > top_k_scores[-1].clamp_(min=0))


def group_pixels(center_points, offsets):
    """
    Assigns each pixel to the center nearest to its own position plus its offset.

    Args:
        center_points: [K, 2] in (y, x) order.
        offsets: [2, H, W] in (offset_y, offset_x) order.

    Returns:
        [1, H, W] ids in [1, K].
    """
    height, width = offsets.size()[1:]
    y_coord, x_coord = torch.meshgrid(
        torch.arange(height, dtype=offsets.dtype, device=offsets.device),
        torch.arange(width, dtype=offsets.dtype, device=offsets.device),
    )
    center_loc = torch.stack((y_coord, x_coord)) + offsets
    center_loc = center_loc.flatten(1).T.unsqueeze_(0)  # [1, H*W, 2]
    distance = torch.norm(center_points.unsqueeze(1) - center_loc, dim=-1)  # [K, H*W]
    return torch.argmin(distance, dim=0).reshape((1, height, width)) + 1


def get_instance_segmentation(
    sem_seg, center_heatmap, offsets, thing_seg, thing_ids, threshold=0.1, nms_kernel=3, top_k=None
):
    """
    Returns:
        [1, H, W] class agnostic instance ids, 0 where `thing_seg` (a [1, H, W] foreground
        mask) is 0; and the centers as [1, K, 2] in (y, x) order.
    """
    center_points = find_instance_center(
        center_heatmap, threshold=threshold, nms_kernel=nms_kernel, top_k=top_k
    )
    if center_points.size(0) == 0:
        return torch.zeros_like(sem_seg), center_points.unsqueeze(0)
    return thing_seg * group_pixels(center_points, offsets), center_points.unsqueeze(0)


def merge_semantic_and_instance(
    sem_seg, ins_seg, semantic_thing_seg, label_divisor, thing_ids, stuff_area, void_label
):
    """
    Returns the [1, H, W] panoptic ids, category * label_divisor + instance: each instance
    takes the majority category of its pixels, stuff smaller than `stuff_area` and
    everything else unassigned is `void_label`.
    """
    pan_seg = torch.zeros_like(sem_seg) + void_label
    is_thing = (ins_seg > 0) & (semantic_thing_seg > 0)

    instances_per_class = Counter()
    for ins_id in torch.unique(ins_seg):
        if ins_id == 0:
            continue
        thing_mask = (ins_seg == ins_id) & is_thing
        if torch.nonzero(thing_mask).size(0) == 0:
            continue
        class_id, _ = torch.mode(sem_seg[thing_mask].view(-1))
        instances_per_class[class_id.item()] += 1
        pan_seg[thing_mask] = class_id * label_divisor + instances_per_class[class_id.item()]

    for class_id in torch.unique(sem_seg):
        if class_id.item() in thing_ids:
            continue
        stuff_mask = (sem_seg == class_id) & (ins_seg == 0)
        if stuff_mask.sum().item() >= stuff_area:
            pan_seg[stuff_mask] = class_id * label_divisor

    return pan_seg


def get_panoptic_segmentation(
    sem_seg,
    center_heatmap,
    offsets,
    thing_ids,
    label_divisor,
    stuff_area,
    void_label,
    threshold=0.1,
    nms_kernel=7,
    top_k=200,
    foreground_mask=None,
):
    """
    Args:
        sem_seg: [1, H, W] predicted category ids.
        center_heatmap: [1, H, W]; offsets: [2, H, W] in (offset_y, offset_x) order.
        foreground_mask: [1, H, W] binary thing mask; derived from sem_seg when None.

    Returns:
        [1, H, W] int64 panoptic ids, and the centers as [1, K, 2].
    """
    if sem_seg.dim() != 3 and sem_seg.size(0) != 1:
        raise ValueError("Semantic prediction with un-supported shape: {}.".format(sem_seg.size()))
    if center_heatmap.dim() != 3:
        raise ValueError(
            "Center prediction with un-supported dimension: {}.".format(center_heatmap.dim())
        )
    if offsets.dim() != 3:
        raise ValueError("Offset prediction with un-supported dimension: {}.".format(offsets.dim()))
    if foreground_mask is not None:
        if foreground_mask.dim() != 3 and foreground_mask.size(0) != 1:
            raise ValueError(
                "Foreground prediction with un-supported shape: {}.".format(sem_seg.size())
            )
        thing_seg = foreground_mask
    else:
        thing_seg = torch.zeros_like(sem_seg)
        for thing_class in list(thing_ids):
            thing_seg[sem_seg == thing_class] = 1

    instance, center = get_instance_segmentation(
        sem_seg,
        center_heatmap,
        offsets,
        thing_seg,
        thing_ids,
        threshold=threshold,
        nms_kernel=nms_kernel,
        top_k=top_k,
    )
    panoptic = merge_semantic_and_instance(
        sem_seg, instance, thing_seg, label_divisor, thing_ids, stuff_area, void_label
    )
    return panoptic, center
