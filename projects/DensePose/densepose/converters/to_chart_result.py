# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Any
import torch

from detectron2.structures.boxes import Boxes

from ..structures.chart_result import DensePoseChartResult, DensePoseChartResultWithConfidences
from .base import BaseConverter
from .to_mask import boxes_to_int_xywh, resample_fine_and_coarse_segm_to_bbox, resize_to_bbox

_CONFIDENCE_NAMES = (
    "sigma_1",
    "sigma_2",
    "kappa_u",
    "kappa_v",
    "fine_segm_confidence",
    "coarse_segm_confidence",
)


class ToChartResultConverter(BaseConverter):
    registry = {}
    dst_type = DensePoseChartResult

    @classmethod
    def convert(cls, predictor_outputs: Any, boxes: Boxes, *args, **kwargs) -> DensePoseChartResult:
        return super().convert(predictor_outputs, boxes, *args, **kwargs)


class ToChartResultConverterWithConfidences(BaseConverter):
    registry = {}
    dst_type = DensePoseChartResultWithConfidences

    @classmethod
    def convert(
        cls, predictor_outputs: Any, boxes: Boxes, *args, **kwargs
    ) -> DensePoseChartResultWithConfidences:
        return super().convert(predictor_outputs, boxes, *args, **kwargs)


def _select_part_channel(values: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    values [1, C, h, w], labels [h, w] -> float32 [h, w] holding, for each pixel,
    the value of the channel its label names; 0 for label 0 and labels >= C.
    """
    num_parts = values.size(1)
    picked = values[0].gather(0, labels.clamp(0, num_parts - 1)[None])[0].float()
    picked[(labels <= 0) | (labels >= num_parts)] = 0
    return picked


def resample_uv_tensors_to_bbox(u, v, labels, box_xywh_abs) -> torch.Tensor:
    """u, v [1, C, H, W], labels [h, w] -> float32 [2, h, w]: U and V of each pixel's label."""
    return torch.stack(
        [_select_part_channel(resize_to_bbox(coords, box_xywh_abs), labels) for coords in (u, v)]
    )


def _to_result(predictor_output, boxes: Boxes, with_confidences: bool):
    assert len(predictor_output) == 1 and len(boxes) == 1, (
        f"Predictor output to result conversion can operate only single outputs"
        f", got {len(predictor_output)} predictor outputs and {len(boxes)} boxes"
    )
    box = boxes_to_int_xywh(boxes)[0]
    labels = resample_fine_and_coarse_segm_to_bbox(predictor_output, box).squeeze(0)
    uv = resample_uv_tensors_to_bbox(predictor_output.u, predictor_output.v, labels, box)
    if not with_confidences:
        return DensePoseChartResult(labels=labels, uv=uv)
    confidences = {}
    for name in _CONFIDENCE_NAMES:
        confidence = getattr(predictor_output, name)
        if confidence is not None:
            confidence = resize_to_bbox(confidence, box)
            # a confidence without one channel per part is taken from its first channel
            if confidence.size(1) == predictor_output.u.size(1):
                confidence = _select_part_channel(confidence, labels)
            else:
                confidence = confidence[0, 0]
        confidences[name] = confidence
    return DensePoseChartResultWithConfidences(labels=labels, uv=uv, **confidences)


def densepose_chart_predictor_output_to_result(predictor_output, boxes: Boxes):
    return _to_result(predictor_output, boxes, False)


def densepose_chart_predictor_output_to_result_with_confidences(predictor_output, boxes: Boxes):
    return _to_result(predictor_output, boxes, True)
