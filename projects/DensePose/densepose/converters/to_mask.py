# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Any, Tuple
import torch
from torch.nn import functional as F

from detectron2.structures.boxes import Boxes, BoxMode
from detectron2.structures.masks import BitMasks

from .base import BaseConverter, IntTupleBox, make_int_box

ImageSizeType = Tuple[int, int]


class ToMaskConverter(BaseConverter):
    registry = {}
    dst_type = BitMasks

    @classmethod
    def convert(
        cls,
        densepose_predictor_outputs: Any,
        boxes: Boxes,
        image_size_hw: ImageSizeType,
        *args,
        **kwargs
    ) -> BitMasks:
        return super().convert(densepose_predictor_outputs, boxes, image_size_hw, *args, **kwargs)


def resize_to_bbox(scores: torch.Tensor, box_xywh_abs: IntTupleBox) -> torch.Tensor:
    """Bilinearly resizes [1, C, H, W] scores to the box size (at least 1x1)."""
    _, _, w, h = box_xywh_abs
    size = max(int(h), 1), max(int(w), 1)
    return F.interpolate(scores, size, mode="bilinear", align_corners=False)


def resample_coarse_segm_tensor_to_bbox(coarse_segm: torch.Tensor, box_xywh_abs: IntTupleBox):
    """coarse_segm [1, K, H, W] -> long labels [1, h, w] of the box pixels"""
    return resize_to_bbox(coarse_segm, box_xywh_abs).argmax(dim=1)


def resample_fine_and_coarse_segm_tensors_to_bbox(
    fine_segm: torch.Tensor, coarse_segm: torch.Tensor, box_xywh_abs: IntTupleBox
):
    """Fine labels [1, h, w] of the box pixels, 0 where the coarse label is background."""
    foreground = resample_coarse_segm_tensor_to_bbox(coarse_segm, box_xywh_abs) > 0
    return resize_to_bbox(fine_segm, box_xywh_abs).argmax(dim=1) * foreground.long()


def resample_fine_and_coarse_segm_to_bbox(predictor_output: Any, box_xywh_abs: IntTupleBox):
    return resample_fine_and_coarse_segm_tensors_to_bbox(
        predictor_output.fine_segm, predictor_output.coarse_segm, box_xywh_abs
    )


def boxes_to_int_xywh(boxes: Boxes):
    boxes_xywh = BoxMode.convert(boxes.tensor.clone(), BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
    return [make_int_box(box) for box in boxes_xywh]


def _labels_to_mask(label_fn, predictor_output, boxes, image_size_hw) -> BitMasks:
    int_boxes = boxes_to_int_xywh(boxes)
    masks = torch.zeros(
        (len(int_boxes), *image_size_hw), dtype=torch.bool, device=boxes.tensor.device
    )
    for i, box in enumerate(int_boxes):
        x, y, w, h = box
        masks[i, y : y + h, x : x + w] = label_fn(predictor_output[i], box) > 0
    return BitMasks(masks)


def predictor_output_with_coarse_segm_to_mask(
    predictor_output: Any, boxes: Boxes, image_size_hw: ImageSizeType
) -> BitMasks:
    return _labels_to_mask(
        lambda output, box: resample_coarse_segm_tensor_to_bbox(output.coarse_segm, box),
        predictor_output,
        boxes,
        image_size_hw,
    )


def predictor_output_with_fine_and_coarse_segm_to_mask(
    predictor_output: Any, boxes: Boxes, image_size_hw: ImageSizeType
) -> BitMasks:
    return _labels_to_mask(
        resample_fine_and_coarse_segm_to_bbox, predictor_output, boxes, image_size_hw
    )
