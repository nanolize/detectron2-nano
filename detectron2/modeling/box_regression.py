# Copyright (c) Facebook, Inc. and its affiliates.
import math
from typing import List, Tuple, Union
import torch
from fvcore.nn import giou_loss, smooth_l1_loss
from torch.nn import functional as F

from detectron2.layers.losses import ciou_loss, diou_loss
from detectron2.layers.wrappers import cat
from detectron2.structures.boxes import Boxes

# Bound on predicted dw and dh, so that exp() of them cannot overflow: a scale of 1000 / 16.
_DEFAULT_SCALE_CLAMP = math.log(1000.0 / 16)


__all__ = ["Box2BoxTransform", "Box2BoxTransformRotated", "Box2BoxTransformLinear"]


def _size_and_center(boxes: torch.Tensor):
    """XYXY boxes (N, 4) -> widths, heights, center x, center y, each (N,)."""
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    return widths, heights, boxes[:, 0] + 0.5 * widths, boxes[:, 1] + 0.5 * heights


@torch.jit.script
class Box2BoxTransform:
    """The R-CNN box parametrization: deltas (dx, dy, dw, dh) shift a box's center by
    (dx * width, dy * height) and scale its size by (exp(dw), exp(dh))."""

    def __init__(
        self, weights: Tuple[float, float, float, float], scale_clamp: float = _DEFAULT_SCALE_CLAMP
    ):
        """weights scale (dx, dy, dw, dh), to give the regression targets about unit variance."""
        self.weights = weights
        self.scale_clamp = scale_clamp

    def get_deltas(self, src_boxes, target_boxes):
        """Both XYXY, shape (N, 4); source boxes must have positive width."""
        assert isinstance(src_boxes, torch.Tensor), type(src_boxes)
        assert isinstance(target_boxes, torch.Tensor), type(target_boxes)

        src_w, src_h, src_x, src_y = _size_and_center(src_boxes)
        tgt_w, tgt_h, tgt_x, tgt_y = _size_and_center(target_boxes)
        wx, wy, ww, wh = self.weights
        deltas = torch.stack(
            (
                wx * (tgt_x - src_x) / src_w,
                wy * (tgt_y - src_y) / src_h,
                ww * torch.log(tgt_w / src_w),
                wh * torch.log(tgt_h / src_h),
            ),
            dim=1,
        )
        assert (src_w > 0).all().item(), "Input boxes to Box2BoxTransform are not valid!"
        return deltas

    def apply_deltas(self, deltas, boxes):
        """deltas (N, k*4) for k classes, boxes (N, 4); returns boxes of deltas' shape."""
        deltas = deltas.float()  # decoding in half precision loses too much
        boxes = boxes.to(deltas.dtype)

        widths, heights, ctr_x, ctr_y = _size_and_center(boxes)
        wx, wy, ww, wh = self.weights
        ctr_x = deltas[:, 0::4] / wx * widths[:, None] + ctr_x[:, None]
        ctr_y = deltas[:, 1::4] / wy * heights[:, None] + ctr_y[:, None]
        half_w = 0.5 * (
            torch.exp(torch.clamp(deltas[:, 2::4] / ww, max=self.scale_clamp)) * widths[:, None]
        )
        half_h = 0.5 * (
            torch.exp(torch.clamp(deltas[:, 3::4] / wh, max=self.scale_clamp)) * heights[:, None]
        )
        pred_boxes = torch.stack(
            (ctr_x - half_w, ctr_y - half_h, ctr_x + half_w, ctr_y + half_h), dim=-1
        )
        return pred_boxes.reshape(deltas.shape)


@torch.jit.script
class Box2BoxTransformRotated:
    """Box2BoxTransform for (x_ctr, y_ctr, w, h, angle) boxes, with a fifth delta that is
    the angle difference in radians. Angles are in degrees, within [-180, 180)."""

    def __init__(
        self,
        weights: Tuple[float, float, float, float, float],
        scale_clamp: float = _DEFAULT_SCALE_CLAMP,
    ):
        self.weights = weights
        self.scale_clamp = scale_clamp

    def get_deltas(self, src_boxes, target_boxes):
        assert isinstance(src_boxes, torch.Tensor), type(src_boxes)
        assert isinstance(target_boxes, torch.Tensor), type(target_boxes)

        src_x, src_y, src_w, src_h, src_a = torch.unbind(src_boxes, dim=1)
        tgt_x, tgt_y, tgt_w, tgt_h, tgt_a = torch.unbind(target_boxes, dim=1)
        wx, wy, ww, wh, wa = self.weights
        da = (tgt_a - src_a + 180.0) % 360.0 - 180.0
        da *= wa * math.pi / 180.0
        deltas = torch.stack(
            (
                wx * (tgt_x - src_x) / src_w,
                wy * (tgt_y - src_y) / src_h,
                ww * torch.log(tgt_w / src_w),
                wh * torch.log(tgt_h / src_h),
                da,
            ),
            dim=1,
        )
        assert (src_w > 0).all().item(), "Input boxes to Box2BoxTransformRotated are not valid!"
        return deltas

    def apply_deltas(self, deltas, boxes):
        """deltas (N, k*5), boxes (N, 5); returns boxes of deltas' shape."""
        assert deltas.shape[1] % 5 == 0 and boxes.shape[1] == 5

        # (N, 5, 1), so that each column broadcasts over the k classes.
        boxes = boxes.to(deltas.dtype).unsqueeze(2)
        widths = boxes[:, 2]
        heights = boxes[:, 3]
        wx, wy, ww, wh, wa = self.weights
        angle = deltas[:, 4::5] / wa * 180.0 / math.pi + boxes[:, 4]
        pred_boxes = torch.stack(
            (
                deltas[:, 0::5] / wx * widths + boxes[:, 0],
                deltas[:, 1::5] / wy * heights + boxes[:, 1],
                torch.exp(torch.clamp(deltas[:, 2::5] / ww, max=self.scale_clamp)) * widths,
                torch.exp(torch.clamp(deltas[:, 3::5] / wh, max=self.scale_clamp)) * heights,
                (angle + 180.0) % 360.0 - 180.0,
            ),
            dim=-1,
        )
        return pred_boxes.reshape(deltas.shape)


class Box2BoxTransformLinear:
    """The FCOS parametrization: deltas are the distances (left, top, right, bottom) from
    the center of the source box to the sides of the target box."""

    def __init__(self, normalize_by_size=True):
        """normalize_by_size: express the distances in units of the source box's size."""
        self.normalize_by_size = normalize_by_size

    def _center_and_size(self, boxes):
        ctr_x = 0.5 * (boxes[:, 0] + boxes[:, 2])
        ctr_y = 0.5 * (boxes[:, 1] + boxes[:, 3])
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        return ctr_x, ctr_y, torch.stack([w, h, w, h], dim=1)

    def get_deltas(self, src_boxes, target_boxes):
        assert isinstance(src_boxes, torch.Tensor), type(src_boxes)
        assert isinstance(target_boxes, torch.Tensor), type(target_boxes)

        ctr_x, ctr_y, size = self._center_and_size(src_boxes)
        deltas = torch.stack(
            (
                ctr_x - target_boxes[:, 0],
                ctr_y - target_boxes[:, 1],
                target_boxes[:, 2] - ctr_x,
                target_boxes[:, 3] - ctr_y,
            ),
            dim=1,
        )
        return deltas / size if self.normalize_by_size else deltas

    def apply_deltas(self, deltas, boxes):
        """Negative distances count as 0. deltas (N, k*4), boxes (N, 4)."""
        deltas = F.relu(deltas)
        ctr_x, ctr_y, size = self._center_and_size(boxes.to(deltas.dtype))
        if self.normalize_by_size:
            deltas = deltas * size
        ctr_x, ctr_y = ctr_x[:, None], ctr_y[:, None]
        pred_boxes = torch.stack(
            (
                ctr_x - deltas[:, 0::4],
                ctr_y - deltas[:, 1::4],
                ctr_x + deltas[:, 2::4],
                ctr_y + deltas[:, 3::4],
            ),
            dim=-1,
        )
        return pred_boxes.reshape(deltas.shape)


_IOU_LOSSES = {"giou": giou_loss, "diou": diou_loss, "ciou": ciou_loss}


def _dense_box_regression_loss(
    anchors: List[Union[Boxes, torch.Tensor]],
    box2box_transform: Box2BoxTransform,
    pred_anchor_deltas: List[torch.Tensor],
    gt_boxes: List[torch.Tensor],
    fg_mask: torch.Tensor,
    box_reg_loss_type="smooth_l1",
    smooth_l1_beta=0.0,
):
    """The summed box regression loss of a dense detector over the anchors that fg_mask
    (N, R) selects. anchors are per feature map and concatenate to R; pred_anchor_deltas
    are per feature map, each (N, Ri, 4); gt_boxes are per image, each (R, 4)."""
    if isinstance(anchors[0], Boxes):
        anchors = type(anchors[0]).cat(anchors).tensor
    else:
        anchors = cat(anchors)
    pred_deltas = cat(pred_anchor_deltas, dim=1)
    if box_reg_loss_type == "smooth_l1":
        gt_deltas = torch.stack([box2box_transform.get_deltas(anchors, k) for k in gt_boxes])
        return smooth_l1_loss(
            pred_deltas[fg_mask], gt_deltas[fg_mask], beta=smooth_l1_beta, reduction="sum"
        )
    if box_reg_loss_type in _IOU_LOSSES:
        pred_boxes = torch.stack([box2box_transform.apply_deltas(k, anchors) for k in pred_deltas])
        return _IOU_LOSSES[box_reg_loss_type](
            pred_boxes[fg_mask], torch.stack(gt_boxes)[fg_mask], reduction="sum"
        )
    raise ValueError(f"Invalid dense box regression loss type '{box_reg_loss_type}'")
