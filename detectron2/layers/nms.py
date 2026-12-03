import torch
from torchvision.ops import boxes as box_ops
from torchvision.ops import nms  # noqa . for compatibility

from detectron2.layers.wrappers import disable_torch_compiler


def batched_nms(
    boxes: torch.Tensor, scores: torch.Tensor, idxs: torch.Tensor, iou_threshold: float
):
    """torchvision's batched_nms on float boxes: fp16 lacks the range that it needs."""
    assert boxes.shape[-1] == 4
    return box_ops.batched_nms(boxes.float(), scores, idxs, iou_threshold)


@disable_torch_compiler
def nms_rotated(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float):
    """
    NMS of boxes (N, 5) in (x_center, y_center, width, height, angle_degrees): returns the
    int64 indices of the kept boxes by decreasing score. Only the IoU decides, so boxes
    that cover the same region at different angles suppress each other.
    """
    return torch.ops.detectron2.nms_rotated(boxes, scores, iou_threshold)


@torch.jit.script_if_tracing
def batched_nms_rotated(
    boxes: torch.Tensor, scores: torch.Tensor, idxs: torch.Tensor, iou_threshold: float
):
    """nms_rotated within each category of `idxs` (N,) separately."""
    assert boxes.shape[-1] == 5

    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)
    boxes = boxes.float()  # fp16 lacks the range that the offsets need
    # Each category is shifted by an offset that separates it from all others. The extent
    # is taken from the minimum as well as the maximum, so that negative coordinates work.
    half_side = torch.max(boxes[:, 2], boxes[:, 3]) / 2
    max_coordinate = (torch.max(boxes[:, 0], boxes[:, 1]) + half_side).max()
    min_coordinate = (torch.min(boxes[:, 0], boxes[:, 1]) - half_side).min()
    offsets = idxs.to(boxes) * (max_coordinate - min_coordinate + 1)
    boxes_for_nms = boxes.clone()
    boxes_for_nms[:, :2] += offsets[:, None]
    return nms_rotated(boxes_for_nms, scores, iou_threshold)
