# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
from typing import Iterable, Optional, Tuple
import cv2

from densepose.structures.data_relative import DensePoseDataRelative

from .base import Boxes, Image, MatrixVisualizer, PointsVisualizer


class DensePoseDataCoarseSegmentationVisualizer:
    def __init__(self, inplace=True, cmap=cv2.COLORMAP_PARULA, alpha=0.7, **kwargs):
        self.mask_visualizer = MatrixVisualizer(
            inplace=inplace,
            cmap=cmap,
            val_scale=255.0 / DensePoseDataRelative.N_BODY_PARTS,
            alpha=alpha,
        )

    def visualize(
        self,
        image_bgr: Image,
        bbox_densepose_datas: Optional[Tuple[Iterable[Boxes], Iterable[DensePoseDataRelative]]],
    ) -> Image:
        if bbox_densepose_datas is None:
            return image_bgr
        for bbox_xywh, densepose_data in zip(*bbox_densepose_datas):
            matrix = densepose_data.segm.numpy()
            mask = (matrix > 0).astype(np.uint8)
            image_bgr = self.mask_visualizer.visualize(image_bgr, mask, matrix, bbox_xywh.numpy())
        return image_bgr


class DensePoseDataPointsVisualizer:
    """Draws the annotated points, colored by `densepose_data_to_value_fn` (uint8 values) if given."""

    def __init__(self, densepose_data_to_value_fn=None, cmap=cv2.COLORMAP_PARULA, **kwargs):
        self.points_visualizer = PointsVisualizer()
        self.densepose_data_to_value_fn = densepose_data_to_value_fn
        self.cmap = cmap

    def visualize(self, image_bgr, bbox_densepose_datas):
        if bbox_densepose_datas is None:
            return image_bgr
        for bbox_xywh, densepose_data in zip(*bbox_densepose_datas):
            x0, y0, w, h = bbox_xywh.numpy()
            x = densepose_data.x.numpy() * w / 255.0 + x0
            y = densepose_data.y.numpy() * h / 255.0 + y0
            colors_bgr = None
            if self.densepose_data_to_value_fn is not None:
                img_colors_bgr = cv2.applyColorMap(
                    self.densepose_data_to_value_fn(densepose_data), self.cmap
                )
                colors_bgr = [[int(v) for v in color.ravel()] for color in img_colors_bgr]
            image_bgr = self.points_visualizer.visualize(image_bgr, zip(x, y), colors_bgr)
        return image_bgr


def _values_for_cmap(values, max_value):
    return (np.clip(values.numpy(), 0, max_value) * 255.0 / max_value).astype(np.uint8)


def _densepose_data_u_for_cmap(densepose_data):
    return _values_for_cmap(densepose_data.u, 1)


def _densepose_data_v_for_cmap(densepose_data):
    return _values_for_cmap(densepose_data.v, 1)


def _densepose_data_i_for_cmap(densepose_data):
    return _values_for_cmap(densepose_data.i, DensePoseDataRelative.N_PART_LABELS)


class DensePoseDataPointsUVisualizer(DensePoseDataPointsVisualizer):
    def __init__(self, **kwargs):
        super().__init__(densepose_data_to_value_fn=_densepose_data_u_for_cmap, **kwargs)


class DensePoseDataPointsVVisualizer(DensePoseDataPointsVisualizer):
    def __init__(self, **kwargs):
        super().__init__(densepose_data_to_value_fn=_densepose_data_v_for_cmap, **kwargs)


class DensePoseDataPointsIVisualizer(DensePoseDataPointsVisualizer):
    def __init__(self, **kwargs):
        super().__init__(densepose_data_to_value_fn=_densepose_data_i_for_cmap, **kwargs)
