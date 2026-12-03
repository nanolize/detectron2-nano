# Copyright (c) Facebook, Inc. and its affiliates.
from dataclasses import fields
from typing import Any, List
import torch

from detectron2.structures.instances import Instances


def densepose_inference(densepose_predictor_output: Any, detections: List[Instances]) -> None:
    """
    Stores in `pred_densepose` of each image's detections its part of the predictor output: a
    dataclass whose tensor fields are [N, ...] over the detections of all images, in order.
    Nothing is stored when the output is None.
    """
    if densepose_predictor_output is None:
        return
    k = 0
    for detection in detections:
        n = len(detection)
        output = {}
        for field in fields(densepose_predictor_output):
            value = getattr(densepose_predictor_output, field.name)
            output[field.name] = value[k : k + n] if isinstance(value, torch.Tensor) else value
        detection.pred_densepose = type(densepose_predictor_output)(**output)
        k += n
