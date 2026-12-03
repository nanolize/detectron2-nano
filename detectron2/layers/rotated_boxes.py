import torch


def pairwise_iou_rotated(boxes1, boxes2):
    """IoU matrix (N, M) of boxes (N, 5) and (M, 5) in (x_center, y_center, width, height, angle)."""
    return torch.ops.detectron2.box_iou_rotated(boxes1, boxes2)
