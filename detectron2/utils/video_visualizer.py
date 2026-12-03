from typing import List

import numpy as np
import pycocotools.mask as mask_util

from detectron2.structures.instances import Instances
from detectron2.utils.visualizer import (
    ColorMode,
    Visualizer,
    _create_text_labels,
    _PanopticPrediction,
)

from .colormap import random_color, random_colors


class _DetectedInstance:
    """color: RGB in [0, 1]; ttl: frames it can still be matched in."""

    __slots__ = ["label", "bbox", "mask_rle", "color", "ttl"]

    def __init__(self, label, bbox, mask_rle, color, ttl):
        self.label = label
        self.bbox = bbox
        self.mask_rle = mask_rle
        self.color = color
        self.ttl = ttl


class VideoVisualizer:
    def __init__(self, metadata, instance_mode=ColorMode.IMAGE):
        self.metadata = metadata
        self._old_instances = []
        assert instance_mode in [
            ColorMode.IMAGE,
            ColorMode.IMAGE_BW,
        ], "Other mode not supported yet."
        self._instance_mode = instance_mode
        self._max_num_instances = self.metadata.get("max_num_instances", 74)
        self._assigned_colors = {}  # tracking ID -> index into the color pool
        self._color_pool = random_colors(self._max_num_instances, rgb=True, maximum=1)
        self._color_idx_set = set(range(len(self._color_pool)))

    def draw_instance_predictions(self, frame, predictions):
        """frame: RGB (H, W, C) in [0, 255]. Colors follow "ID" if a tracker set it, else IoU."""
        frame_visualizer = Visualizer(frame, self.metadata)
        num_instances = len(predictions)
        if num_instances == 0:
            return frame_visualizer.output

        def field(name):
            return predictions.get(name) if predictions.has(name) else None

        boxes = predictions.pred_boxes.tensor.numpy() if predictions.has("pred_boxes") else None
        classes = predictions.pred_classes.numpy() if predictions.has("pred_classes") else None
        keypoints = field("pred_keypoints")
        masks = field("pred_masks")
        periods = field("ID_period")
        period_threshold = self.metadata.get("period_threshold", 0)
        visibilities = (
            [True] * num_instances if periods is None else [x > period_threshold for x in periods]
        )

        if predictions.has("COLOR"):
            colors = predictions.COLOR
        elif predictions.has("ID"):
            colors = self._assign_colors_by_id(predictions)
        else:
            colors = self._assign_colors(
                [
                    _DetectedInstance(classes[i], boxes[i], mask_rle=None, color=None, ttl=8)
                    for i in range(num_instances)
                ]
            )

        labels = _create_text_labels(
            classes, field("scores"), self.metadata.get("thing_classes", None)
        )

        alpha = 0.5
        if self._instance_mode == ColorMode.IMAGE_BW:
            frame_visualizer.output.reset_image(
                frame_visualizer._create_grayscale_image(
                    (masks.any(dim=0) > 0).numpy() if masks is not None else None
                )
            )
            alpha = 0.3

        def visible(values):
            if values is not None:
                return [v for v, shown in zip(values, visibilities) if shown]

        frame_visualizer.overlay_instances(
            # boxes distract when there are masks
            boxes=None if masks is not None else boxes[visibilities],
            masks=None if masks is None else masks[visibilities],
            labels=visible(labels),
            keypoints=None if keypoints is None else keypoints[visibilities],
            assigned_colors=visible(colors),
            alpha=alpha,
        )
        return frame_visualizer.output

    def draw_sem_seg(self, frame, sem_seg, area_threshold=None):
        """sem_seg: (H, W) array or tensor of integer labels."""
        frame_visualizer = Visualizer(frame, self.metadata)
        frame_visualizer.draw_sem_seg(sem_seg, area_threshold=None)
        return frame_visualizer.output

    def draw_panoptic_seg_predictions(
        self, frame, panoptic_seg, segments_info, area_threshold=None, alpha=0.5
    ):
        frame_visualizer = Visualizer(frame, self.metadata, instance_mode=self._instance_mode)
        pred = _PanopticPrediction(panoptic_seg, segments_info, self.metadata)
        frame_visualizer._draw_stuff_segments(pred, alpha, area_threshold)

        all_instances = list(pred.instance_masks())
        if not all_instances:
            return frame_visualizer.output
        masks, sinfo = list(zip(*all_instances))
        masks_rles = mask_util.encode(
            np.asarray(np.asarray(masks).transpose(1, 2, 0), dtype=np.uint8, order="F")
        )
        assert len(masks_rles) == len(masks)

        category_ids = [x["category_id"] for x in sinfo]
        colors = self._assign_colors(
            [
                _DetectedInstance(category_id, bbox=None, mask_rle=rle, color=None, ttl=8)
                for category_id, rle in zip(category_ids, masks_rles)
            ]
        )
        frame_visualizer.overlay_instances(
            boxes=None,
            masks=masks,
            labels=[self.metadata.thing_classes[k] for k in category_ids],
            keypoints=None,
            assigned_colors=colors,
            alpha=alpha,
        )
        return frame_visualizer.output

    def _assign_colors(self, instances):
        """Colors by IoU with the remembered instances of the same label; updates those."""
        is_crowd = np.zeros((len(instances),), dtype=bool)
        if instances[0].bbox is None:
            assert instances[0].mask_rle is not None
            attribute, threshold = "mask_rle", 0.5
        else:
            attribute, threshold = "bbox", 0.6
        ious = mask_util.iou(
            [getattr(x, attribute) for x in self._old_instances],
            [getattr(x, attribute) for x in instances],
            is_crowd,
        )
        if len(ious) == 0:
            ious = np.zeros((len(self._old_instances), len(instances)), dtype="float32")

        for old_idx, old in enumerate(self._old_instances):
            for new_idx, new in enumerate(instances):
                if old.label != new.label:
                    ious[old_idx, new_idx] = 0

        ious = np.asarray(ious)
        matched_new_per_old = ious.argmax(axis=1)
        max_iou_per_old = ious.max(axis=1)

        extra_instances = []
        for idx, inst in enumerate(self._old_instances):
            if max_iou_per_old[idx] > threshold:
                new = instances[matched_new_per_old[idx]]
                if new.color is None:
                    new.color = inst.color
                    continue
            # the detector may only have missed it in this frame
            inst.ttl -= 1
            if inst.ttl > 0:
                extra_instances.append(inst)

        for inst in instances:
            if inst.color is None:
                inst.color = random_color(rgb=True, maximum=1)
        self._old_instances = instances[:] + extra_instances
        return [d.color for d in instances]

    def _assign_colors_by_id(self, instances: Instances) -> List:
        colors = []
        untracked_ids = set(self._assigned_colors.keys())
        for id in instances.ID:
            if id in self._assigned_colors:
                untracked_ids.remove(id)
            else:
                assert (
                    len(self._color_idx_set) >= 1
                ), f"Number of id exceeded maximum, \
                    max = {self._max_num_instances}"
                self._assigned_colors[id] = self._color_idx_set.pop()
            colors.append(self._color_pool[self._assigned_colors[id]])
        # the colors of the IDs that are gone can be used again
        for id in untracked_ids:
            self._color_idx_set.add(self._assigned_colors.pop(id))
        return colors
