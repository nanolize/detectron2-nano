# Copyright (c) Facebook, Inc. and its affiliates.
import logging
import torch

from detectron2.layers.nms import batched_nms
from detectron2.structures.instances import Instances

from densepose.converters.to_chart_result import ToChartResultConverterWithConfidences

from .base import CompoundVisualizer
from .bounding_box import BoundingBoxVisualizer, ScoredBoundingBoxVisualizer
from .densepose_outputs_vertex import DensePoseOutputsVertexVisualizer
from .densepose_results import DensePoseResultsVisualizer

# Extractors take instances and an optional selection (mask or indices) of them.


def extract_scores_from_instances(instances: Instances, select=None):
    if instances.has("scores"):
        return instances.scores if select is None else instances.scores[select]
    return None


def extract_boxes_xywh_from_instances(instances: Instances, select=None):
    if instances.has("pred_boxes"):
        boxes_xywh = instances.pred_boxes.tensor.clone()
        boxes_xywh[:, 2] -= boxes_xywh[:, 0]
        boxes_xywh[:, 3] -= boxes_xywh[:, 1]
        return boxes_xywh if select is None else boxes_xywh[select]
    return None


def create_extractor(visualizer: object):
    """Returns the extractor of the data that the visualizer takes; None if there is none."""
    if isinstance(visualizer, CompoundVisualizer):
        return CompoundExtractor([create_extractor(v) for v in visualizer.visualizers])
    elif isinstance(visualizer, DensePoseResultsVisualizer):
        return DensePoseResultExtractor()
    elif isinstance(visualizer, ScoredBoundingBoxVisualizer):
        return CompoundExtractor([extract_boxes_xywh_from_instances, extract_scores_from_instances])
    elif isinstance(visualizer, BoundingBoxVisualizer):
        return extract_boxes_xywh_from_instances
    elif isinstance(visualizer, DensePoseOutputsVertexVisualizer):
        return DensePoseOutputsExtractor()
    logging.getLogger(__name__).error(f"Could not create extractor for {visualizer}")
    return None


class BoundingBoxExtractor:
    def __call__(self, instances: Instances):
        return extract_boxes_xywh_from_instances(instances)


class ScoredBoundingBoxExtractor:
    def __call__(self, instances: Instances, select=None):
        scores = extract_scores_from_instances(instances)
        boxes_xywh = extract_boxes_xywh_from_instances(instances)
        if (scores is None) or (boxes_xywh is None):
            return (boxes_xywh, scores)
        if select is not None:
            scores = scores[select]
            boxes_xywh = boxes_xywh[select]
        return (boxes_xywh, scores)


class DensePoseResultExtractor:
    """Extracts the chart results with confidences and the (unselected) XYWH boxes."""

    def __call__(self, instances: Instances, select=None):
        if not (instances.has("pred_densepose") and instances.has("pred_boxes")):
            return None, None
        dpout = instances.pred_densepose
        boxes_xyxy = instances.pred_boxes
        boxes_xywh = extract_boxes_xywh_from_instances(instances)
        if select is not None:
            dpout = dpout[select]
            boxes_xyxy = boxes_xyxy[select]
        converter = ToChartResultConverterWithConfidences()
        results = [converter.convert(dpout[i], boxes_xyxy[[i]]) for i in range(len(dpout))]
        return results, boxes_xywh


class DensePoseOutputsExtractor:
    """Extracts the predictor outputs, the (unselected) XYWH boxes and the predicted classes."""

    def __call__(self, instances: Instances, select=None):
        if not (instances.has("pred_densepose") and instances.has("pred_boxes")):
            return None, None, None

        dpout = instances.pred_densepose
        boxes_xywh = extract_boxes_xywh_from_instances(instances)
        classes = instances.pred_classes.tolist() if instances.has("pred_classes") else None
        if select is not None:
            dpout = dpout[select]
            if classes is not None:
                classes = classes[select]
        return dpout, boxes_xywh, classes


class CompoundExtractor:
    def __init__(self, extractors):
        self.extractors = extractors

    def __call__(self, instances: Instances, select=None):
        return [extractor(instances, select) for extractor in self.extractors]


class NmsFilteredExtractor:
    def __init__(self, extractor, iou_threshold):
        self.extractor = extractor
        self.iou_threshold = iou_threshold

    def __call__(self, instances: Instances, select=None):
        scores = extract_scores_from_instances(instances)
        boxes_xywh = extract_boxes_xywh_from_instances(instances)
        if boxes_xywh is None:
            return None
        select_local_idx = batched_nms(
            boxes_xywh,
            scores,
            torch.zeros(len(scores), dtype=torch.int32),
            iou_threshold=self.iou_threshold,
        ).squeeze()
        select_local = torch.zeros(len(boxes_xywh), dtype=torch.bool, device=boxes_xywh.device)
        select_local[select_local_idx] = True
        select = select_local if select is None else (select & select_local)
        return self.extractor(instances, select=select)


class ScoreThresholdedExtractor:
    def __init__(self, extractor, min_score):
        self.extractor = extractor
        self.min_score = min_score

    def __call__(self, instances: Instances, select=None):
        scores = extract_scores_from_instances(instances)
        if scores is None:
            return None
        select_local = scores > self.min_score
        select = select_local if select is None else (select & select_local)
        return self.extractor(instances, select=select)
