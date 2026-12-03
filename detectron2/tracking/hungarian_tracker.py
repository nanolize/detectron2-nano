import copy
from typing import Dict

import numpy as np
from scipy.optimize import linear_sum_assignment

from detectron2.config.config import CfgNode as CfgNode_
from detectron2.config.config import configurable
from detectron2.structures.instances import Instances

from .base_tracker import BaseTracker


class BaseHungarianTracker(BaseTracker):
    """Matches by solving the assignment problem on a subclass's cost matrix."""

    @configurable
    def __init__(
        self,
        video_height: int,
        video_width: int,
        max_num_instances: int = 200,
        max_lost_frame_count: int = 0,
        min_box_rel_dim: float = 0.02,
        min_instance_period: int = 1,
        **kwargs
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

    @classmethod
    def from_config(cls, cfg: CfgNode_) -> Dict:
        raise NotImplementedError("Calling HungarianTracker::from_config")

    def build_cost_matrix(self, instances: Instances, prev_instances: Instances) -> np.ndarray:
        raise NotImplementedError("Calling HungarianTracker::build_matrix")

    def update(self, instances: Instances) -> Instances:
        if instances.has("pred_keypoints"):
            raise NotImplementedError("Need to add support for keypoints")
        instances = self._initialize_extra_fields(instances)
        if self._prev_instances is not None:
            self._untracked_prev_idx = set(range(len(self._prev_instances)))
            cost_matrix = self.build_cost_matrix(instances, self._prev_instances)
            matched_idx, matched_prev_idx = linear_sum_assignment(cost_matrix)
            instances = self._process_matched_idx(instances, matched_idx, matched_prev_idx)
            instances = self._process_unmatched_idx(instances, matched_idx)
            instances = self._process_unmatched_prev_idx(instances, matched_prev_idx)
        self._prev_instances = copy.deepcopy(instances)
        return instances

    def _process_matched_idx(
        self, instances: Instances, matched_idx: np.ndarray, matched_prev_idx: np.ndarray
    ) -> Instances:
        assert matched_idx.size == matched_prev_idx.size
        prev = self._prev_instances
        for idx, prev_idx in zip(matched_idx, matched_prev_idx):
            instances.ID[idx] = prev.ID[prev_idx]
            instances.ID_period[idx] = prev.ID_period[prev_idx] + 1
            instances.lost_frame_count[idx] = 0
        return instances

    def _process_unmatched_idx(self, instances: Instances, matched_idx: np.ndarray) -> Instances:
        return self._assign_ids_to_unmatched(instances, set(matched_idx))

    def _process_unmatched_prev_idx(
        self, instances: Instances, matched_prev_idx: np.ndarray
    ) -> Instances:
        untracked = set(range(len(self._prev_instances))).difference(set(matched_prev_idx))
        return self._append_lost_instances(instances, untracked, ("pred_masks",))
