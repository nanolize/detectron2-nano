import copy
from typing import List

import numpy as np

from detectron2.config.config import CfgNode as CfgNode_
from detectron2.config.config import configurable
from detectron2.structures.boxes import pairwise_iou
from detectron2.structures.instances import Instances

from .base_tracker import TRACKER_HEADS_REGISTRY, BaseTracker


@TRACKER_HEADS_REGISTRY.register()
class BBoxIOUTracker(BaseTracker):
    """Matches each instance to the first unmatched previous one with enough box IoU."""

    @configurable
    def __init__(
        self,
        *,
        video_height: int,
        video_width: int,
        max_num_instances: int = 200,
        max_lost_frame_count: int = 0,
        min_box_rel_dim: float = 0.02,
        min_instance_period: int = 1,
        track_iou_threshold: float = 0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._set_video_params(
            video_height,
            video_width,
            max_num_instances,
            max_lost_frame_count,
            min_box_rel_dim,
            min_instance_period,
        )
        self._track_iou_threshold = track_iou_threshold

    @classmethod
    def from_config(cls, cfg: CfgNode_):
        return cls._bbox_iou_tracker_args(cfg)

    def update(self, instances: Instances) -> Instances:
        instances = self._initialize_extra_fields(instances)
        if self._prev_instances is not None:
            iou_all = pairwise_iou(
                boxes1=instances.pred_boxes, boxes2=self._prev_instances.pred_boxes
            )
            bbox_pairs = self._create_prediction_pairs(instances, iou_all)
            self._reset_fields()
            for pair in bbox_pairs:
                idx = pair["idx"]
                prev_id = pair["prev_id"]
                if (
                    idx in self._matched_idx
                    or prev_id in self._matched_ID
                    or pair["IoU"] < self._track_iou_threshold
                ):
                    continue
                instances.ID[idx] = prev_id
                instances.ID_period[idx] = pair["prev_period"] + 1
                instances.lost_frame_count[idx] = 0
                self._matched_idx.add(idx)
                self._matched_ID.add(prev_id)
                self._untracked_prev_idx.remove(pair["prev_idx"])
            instances = self._assign_new_id(instances)
            instances = self._merge_untracked_instances(instances)
        self._prev_instances = copy.deepcopy(instances)
        return instances

    def _create_prediction_pairs(self, instances: Instances, iou_all: np.ndarray) -> List:
        prev = self._prev_instances
        return [
            {
                "idx": i,
                "prev_idx": j,
                "prev_id": prev.ID[j],
                "IoU": iou_all[i, j],
                "prev_period": prev.ID_period[j],
            }
            for i in range(len(instances))
            for j in range(len(prev))
        ]

    def _reset_fields(self):
        self._matched_idx = set()
        self._matched_ID = set()
        self._untracked_prev_idx = set(range(len(self._prev_instances)))

    def _assign_new_id(self, instances: Instances) -> Instances:
        return self._assign_ids_to_unmatched(instances, self._matched_idx)

    def _merge_untracked_instances(self, instances: Instances) -> Instances:
        return self._append_lost_instances(
            instances,
            self._untracked_prev_idx,
            ("pred_masks", "pred_keypoints", "pred_keypoint_heatmaps"),
        )
