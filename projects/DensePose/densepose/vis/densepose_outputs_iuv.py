# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
from typing import Optional, Tuple
import cv2

from densepose.structures.chart import DensePoseChartPredictorOutput
from densepose.structures.data_relative import DensePoseDataRelative

from .base import Boxes, Image, MatrixVisualizer


class DensePoseOutputsVisualizer:
    """Visualizes the fine segmentation ("I") or the "U" or "V" coordinates of chart outputs."""

    def __init__(
        self, inplace=True, cmap=cv2.COLORMAP_PARULA, alpha=0.7, to_visualize=None, **kwargs
    ):
        assert to_visualize in "IUV", "can only visualize IUV"
        self.to_visualize = to_visualize
        val_scale = 255.0 / DensePoseDataRelative.N_PART_LABELS if to_visualize == "I" else 1.0
        self.mask_visualizer = MatrixVisualizer(
            inplace=inplace, cmap=cmap, val_scale=val_scale, alpha=alpha
        )

    def visualize(
        self,
        image_bgr: Image,
        dp_output_with_bboxes: Tuple[Optional[DensePoseChartPredictorOutput], Optional[Boxes]],
    ) -> Image:
        densepose_output, bboxes_xywh = dp_output_with_bboxes
        if densepose_output is None or bboxes_xywh is None:
            return image_bgr

        assert isinstance(
            densepose_output, DensePoseChartPredictorOutput
        ), "DensePoseChartPredictorOutput expected, {} encountered".format(type(densepose_output))

        S = densepose_output.coarse_segm
        N = S.size(0)
        for name, tensor in (
            ("I", densepose_output.fine_segm),
            ("U", densepose_output.u),
            ("V", densepose_output.v),
        ):
            assert N == tensor.size(
                0
            ), "densepose outputs S {} and {} {} should have equal first dim size".format(
                S.size(), name, tensor.size()
            )
        assert N == len(
            bboxes_xywh
        ), "number of bounding boxes {} should be equal to first dim size of outputs {}".format(
            len(bboxes_xywh), N
        )
        for n in range(N):
            Sn = S[n].argmax(dim=0)
            In = densepose_output.fine_segm[n].argmax(dim=0) * (Sn > 0).long()
            segmentation = In.cpu().numpy().astype(np.uint8)
            mask = (segmentation > 0).astype(np.uint8)
            if self.to_visualize == "I":
                vis = segmentation
            else:
                values = densepose_output.u if self.to_visualize == "U" else densepose_output.v
                values = values[n].cpu().numpy().astype(np.float32)
                vis = np.zeros(segmentation.shape, dtype=np.float32)
                for part_id in range(values.shape[0]):
                    part = segmentation == part_id
                    vis[part] = values[part_id][part].clip(0, 1) * 255
            image_bgr = self.mask_visualizer.visualize(image_bgr, mask, vis, bboxes_xywh[n])
        return image_bgr


class DensePoseOutputsUVisualizer(DensePoseOutputsVisualizer):
    def __init__(self, inplace=True, cmap=cv2.COLORMAP_PARULA, alpha=0.7, **kwargs):
        super().__init__(inplace=inplace, cmap=cmap, alpha=alpha, to_visualize="U", **kwargs)


class DensePoseOutputsVVisualizer(DensePoseOutputsVisualizer):
    def __init__(self, inplace=True, cmap=cv2.COLORMAP_PARULA, alpha=0.7, **kwargs):
        super().__init__(inplace=inplace, cmap=cmap, alpha=alpha, to_visualize="V", **kwargs)


class DensePoseOutputsFineSegmentationVisualizer(DensePoseOutputsVisualizer):
    def __init__(self, inplace=True, cmap=cv2.COLORMAP_PARULA, alpha=0.7, **kwargs):
        super().__init__(inplace=inplace, cmap=cmap, alpha=alpha, to_visualize="I", **kwargs)
