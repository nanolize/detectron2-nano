# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
import torch


class PanopticDeepLabTargetGenerator:
    def __init__(
        self,
        ignore_label,
        thing_ids,
        sigma=8,
        ignore_stuff_in_offset=False,
        small_instance_area=0,
        small_instance_weight=1,
        ignore_crowd_in_semantic=False,
    ):
        """
        Thing instances smaller than `small_instance_area` get `small_instance_weight` as
        semantic loss weight; `sigma` is that of the Gaussian drawn at each instance center.
        """
        self.ignore_label = ignore_label
        self.thing_ids = set(thing_ids)
        self.ignore_stuff_in_offset = ignore_stuff_in_offset
        self.small_instance_area = small_instance_area
        self.small_instance_weight = small_instance_weight
        self.ignore_crowd_in_semantic = ignore_crowd_in_semantic
        self.sigma = sigma
        x = np.arange(0, 6 * sigma + 3, 1, float)
        center = 3 * sigma + 1
        self.g = np.exp(-((x - center) ** 2 + (x[:, np.newaxis] - center) ** 2) / (2 * sigma**2))

    def __call__(self, panoptic, segments_info):
        """
        Args:
            panoptic: array of panoptic ids, (H, W).
            segments_info (list[dict]): as in the detectron2 dataset format.

        Returns:
            dict: sem_seg (H, W); center heatmap (H, W); center_points, a list of [y, x];
            offset (2, H, W) to the instance center in (y, x) order; sem_seg_weights (H, W);
            center_weights and offset_weights (1, H, W), 0 where the loss is ignored.
        """
        height, width = panoptic.shape[:2]
        semantic = np.zeros_like(panoptic, dtype=np.uint8) + self.ignore_label
        center = np.zeros((height, width), dtype=np.float32)
        center_pts = []
        offset = np.zeros((2, height, width), dtype=np.float32)
        y_coord, x_coord = np.meshgrid(
            np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij"
        )
        semantic_weights = np.ones_like(panoptic, dtype=np.uint8)
        # Ignored regions stay 0: unlabeled, crowd, and (for offsets, optionally) stuff.
        center_weights = np.zeros_like(panoptic, dtype=np.uint8)
        offset_weights = np.zeros_like(panoptic, dtype=np.uint8)
        reach = 3 * self.sigma
        for seg in segments_info:
            cat_id = seg["category_id"]
            mask = panoptic == seg["id"]
            is_thing = cat_id in self.thing_ids
            if not (self.ignore_crowd_in_semantic and seg["iscrowd"]):
                semantic[mask] = cat_id
            if not seg["iscrowd"]:
                center_weights[mask] = 1
                if not self.ignore_stuff_in_offset or is_thing:
                    offset_weights[mask] = 1
            if not is_thing:
                continue
            mask_index = np.where(mask)
            area = len(mask_index[0])
            if area == 0:
                continue
            if area < self.small_instance_area:
                semantic_weights[mask] = self.small_instance_weight

            center_y, center_x = np.mean(mask_index[0]), np.mean(mask_index[1])
            center_pts.append([center_y, center_x])

            y, x = int(round(center_y)), int(round(center_x))
            # Window of the Gaussian in the image, [left, right) x [top, bottom), before clipping.
            left, top = int(np.round(x - reach - 1)), int(np.round(y - reach - 1))
            right, bottom = int(np.round(x + reach + 2)), int(np.round(y + reach + 2))
            right, bottom = min(right, width), min(bottom, height)
            window = (slice(max(0, top), bottom), slice(max(0, left), right))
            center[window] = np.maximum(
                center[window],
                self.g[max(0, -top) : bottom - top, max(0, -left) : right - left],
            )

            offset[0][mask_index] = center_y - y_coord[mask_index]
            offset[1][mask_index] = center_x - x_coord[mask_index]

        def as_float(a):
            return torch.as_tensor(a.astype(np.float32))

        return dict(
            sem_seg=torch.as_tensor(semantic.astype("long")),
            center=as_float(center),
            center_points=center_pts,
            offset=as_float(offset),
            sem_seg_weights=as_float(semantic_weights),
            center_weights=as_float(center_weights[None]),
            offset_weights=as_float(offset_weights[None]),
        )
