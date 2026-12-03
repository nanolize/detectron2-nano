import math
import torch


def _iou_and_center_penalty(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float):
    """IoU, and the squared center distance over the squared diagonal of the enclosing box."""
    x1, y1, x2, y2 = boxes1.unbind(dim=-1)
    x1g, y1g, x2g, y2g = boxes2.unbind(dim=-1)

    assert (x2 >= x1).all(), "bad box: x1 larger than x2"
    assert (y2 >= y1).all(), "bad box: y1 larger than y2"

    w_inter = torch.min(x2, x2g) - torch.max(x1, x1g)
    h_inter = torch.min(y2, y2g) - torch.max(y1, y1g)
    overlapping = (h_inter > 0) & (w_inter > 0)
    intsct = torch.where(overlapping, w_inter * h_inter, torch.zeros_like(x1))
    union = (x2 - x1) * (y2 - y1) + (x2g - x1g) * (y2g - y1g) - intsct + eps
    iou = intsct / union

    w_enclose = torch.max(x2, x2g) - torch.min(x1, x1g)
    h_enclose = torch.max(y2, y2g) - torch.min(y1, y1g)
    diag_len = (w_enclose**2) + (h_enclose**2) + eps

    distance = (((x2 + x1) / 2 - (x1g + x2g) / 2) ** 2) + (((y2 + y1) / 2 - (y1g + y2g) / 2) ** 2)
    return iou, distance / diag_len


def _reduce(loss: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "mean":
        return loss.mean() if loss.numel() > 0 else 0.0 * loss.sum()
    if reduction == "sum":
        return loss.sum()
    return loss


def diou_loss(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    reduction: str = "none",
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Distance-IoU loss (https://arxiv.org/abs/1911.08287) of XYXY boxes of shape (N, 4) or (4,).
    reduction: "none", "mean" or "sum".
    """
    iou, penalty = _iou_and_center_penalty(boxes1, boxes2, eps)
    return _reduce(1 - iou + penalty, reduction)


def ciou_loss(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    reduction: str = "none",
    eps: float = 1e-7,
) -> torch.Tensor:
    """Complete-IoU loss of the same paper: DIoU plus an aspect ratio term. Arguments as in diou_loss."""
    iou, penalty = _iou_and_center_penalty(boxes1, boxes2, eps)

    x1, y1, x2, y2 = boxes1.unbind(dim=-1)
    x1g, y1g, x2g, y2g = boxes2.unbind(dim=-1)
    ratio_gt = torch.atan((x2g - x1g) / (y2g - y1g))
    ratio_pred = torch.atan((x2 - x1) / (y2 - y1))
    v = (4 / (math.pi**2)) * torch.pow(ratio_gt - ratio_pred, 2)
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)

    return _reduce(1 - iou + penalty + alpha * v, reduction)
