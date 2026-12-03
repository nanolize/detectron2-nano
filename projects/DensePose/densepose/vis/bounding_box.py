# Copyright (c) Facebook, Inc. and its affiliates.
from .base import RectangleVisualizer, TextVisualizer


class BoundingBoxVisualizer:
    def __init__(self):
        self.rectangle_visualizer = RectangleVisualizer()

    def visualize(self, image_bgr, boxes_xywh):
        for bbox_xywh in boxes_xywh:
            image_bgr = self.rectangle_visualizer.visualize(image_bgr, bbox_xywh)
        return image_bgr


class ScoredBoundingBoxVisualizer:
    def __init__(self, bbox_visualizer_params=None, score_visualizer_params=None, **kwargs):
        self.visualizer_bbox = RectangleVisualizer(**(bbox_visualizer_params or {}))
        self.visualizer_score = TextVisualizer(**(score_visualizer_params or {}))

    def visualize(self, image_bgr, scored_bboxes):
        boxes_xywh, box_scores = scored_bboxes
        assert len(boxes_xywh) == len(
            box_scores
        ), "Number of bounding boxes {} should be equal to the number of scores {}".format(
            len(boxes_xywh), len(box_scores)
        )
        for box_xywh, score in zip(boxes_xywh, box_scores):
            image_bgr = self.visualizer_bbox.visualize(image_bgr, box_xywh)
            image_bgr = self.visualizer_score.visualize(
                image_bgr, "{0:6.4f}".format(score), (box_xywh[0], box_xywh[1])
            )
        return image_bgr
