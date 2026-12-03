import numpy as np
import torch

from detectron2.config.config import CfgNode as CfgNode_
from detectron2.config.config import configurable
from detectron2.structures.boxes import Boxes
from detectron2.structures.instances import Instances
from detectron2.utils.registry import Registry

TRACKER_HEADS_REGISTRY = Registry("TRACKER_HEADS")
TRACKER_HEADS_REGISTRY.__doc__ = """
Registry of tracker classes.
"""


class BaseTracker:
    """Trackers add the lists ID, ID_period and lost_frame_count to the Instances of a frame."""

    @configurable
    def __init__(self, **kwargs):
        self._prev_instances = None
        self._matched_idx = set()  # indices of the current frame that were matched
        self._matched_ID = set()
        self._untracked_prev_idx = set()  # indices of the previous frame that were not matched
        self._id_count = 0  # the next new ID

    @classmethod
    def from_config(cls, cfg: CfgNode_):
        raise NotImplementedError("Calling BaseTracker::from_config")

    def update(self, predictions: Instances) -> Instances:
        """Returns the predictions of the current frame with IDs assigned."""
        raise NotImplementedError("Calling BaseTracker::update")

    def _set_video_params(
        self,
        video_height,
        video_width,
        max_num_instances,
        max_lost_frame_count,
        min_box_rel_dim,
        min_instance_period,
    ):
        self._video_height = video_height
        self._video_width = video_width
        self._max_num_instances = max_num_instances
        self._max_lost_frame_count = max_lost_frame_count
        self._min_box_rel_dim = min_box_rel_dim
        self._min_instance_period = min_instance_period

    def _initialize_extra_fields(self, instances: Instances) -> Instances:
        for field in ("ID", "ID_period", "lost_frame_count"):
            if not instances.has(field):
                instances.set(field, [None] * len(instances))
        if self._prev_instances is None:
            instances.ID = list(range(len(instances)))
            self._id_count += len(instances)
            instances.ID_period = [1] * len(instances)
            instances.lost_frame_count = [0] * len(instances)
        return instances

    def _assign_ids_to_unmatched(self, instances: Instances, matched_idx) -> Instances:
        for idx in set(range(len(instances))).difference(matched_idx):
            instances.ID[idx] = self._id_count
            self._id_count += 1
            instances.ID_period[idx] = 1
            instances.lost_frame_count[idx] = 0
        return instances

    def _append_lost_instances(self, instances: Instances, untracked_prev_idx, optional_fields):
        """Appends the unmatched previous instances that are still worth keeping."""
        prev = self._prev_instances
        prev_bboxes = list(prev.pred_boxes)
        kept = []
        for idx in untracked_prev_idx:
            x_left, y_top, x_right, y_bot = prev_bboxes[idx]
            if not (
                (1.0 * (x_right - x_left) / self._video_width < self._min_box_rel_dim)
                or (1.0 * (y_bot - y_top) / self._video_height < self._min_box_rel_dim)
                or prev.lost_frame_count[idx] >= self._max_lost_frame_count
                or prev.ID_period[idx] <= self._min_instance_period
            ):
                kept.append(idx)

        lost = Instances(
            image_size=instances.image_size,
            pred_boxes=Boxes(torch.FloatTensor([list(prev_bboxes[i].numpy()) for i in kept])),
            pred_classes=torch.IntTensor([int(prev.pred_classes[i]) for i in kept]),
            scores=torch.FloatTensor([float(prev.scores[i]) for i in kept]),
            ID=[prev.ID[i] for i in kept],
            ID_period=[prev.ID_period[i] for i in kept],
            lost_frame_count=[prev.lost_frame_count[i] + 1 for i in kept],
        )
        for field in optional_fields:
            if instances.has(field):
                is_heatmap = field == "pred_keypoint_heatmaps"
                dtype = np.float32 if is_heatmap else np.uint8
                values = [prev.get(field)[i].numpy().astype(dtype) for i in kept]
                lost.set(field, (torch.FloatTensor if is_heatmap else torch.IntTensor)(values))
        return Instances.cat([instances, lost])

    @classmethod
    def _bbox_iou_tracker_args(cls, cfg: CfgNode_):
        heads = cfg.TRACKER_HEADS
        assert "VIDEO_HEIGHT" in heads
        assert "VIDEO_WIDTH" in heads
        return {
            "_target_": f"{cls.__module__}.{cls.__name__}",
            "video_height": heads.get("VIDEO_HEIGHT"),
            "video_width": heads.get("VIDEO_WIDTH"),
            "max_num_instances": heads.get("MAX_NUM_INSTANCES", 200),
            "max_lost_frame_count": heads.get("MAX_LOST_FRAME_COUNT", 0),
            "min_box_rel_dim": heads.get("MIN_BOX_REL_DIM", 0.02),
            "min_instance_period": heads.get("MIN_INSTANCE_PERIOD", 1),
            "track_iou_threshold": heads.get("TRACK_IOU_THRESHOLD", 0.5),
        }


def build_tracker_head(cfg: CfgNode_) -> BaseTracker:
    return TRACKER_HEADS_REGISTRY.get(cfg.TRACKER_HEADS.TRACKER_NAME)(cfg)
