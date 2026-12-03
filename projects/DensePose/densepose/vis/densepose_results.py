# Copyright (c) Facebook, Inc. and its affiliates.
import logging
import numpy as np
from typing import List, Optional, Tuple
import cv2
import torch

from densepose.structures.chart_result import DensePoseChartResult
from densepose.structures.data_relative import DensePoseDataRelative

from .base import Boxes, Image, MatrixVisualizer


class DensePoseResultsVisualizer:
    """
    Base of the visualizers of chart results. A subclass draws the uint8 array [3, H, W] of
    the I, U and V values (U and V scaled to 0..255) of each result into a context.
    """

    def visualize(
        self,
        image_bgr: Image,
        results_and_boxes_xywh: Tuple[Optional[List[DensePoseChartResult]], Optional[Boxes]],
    ) -> Image:
        densepose_result, boxes_xywh = results_and_boxes_xywh
        if densepose_result is None or boxes_xywh is None:
            return image_bgr

        boxes_xywh = boxes_xywh.cpu().numpy()
        context = self.create_visualization_context(image_bgr)
        for i, result in enumerate(densepose_result):
            iuv_array = torch.cat(
                (result.labels[None].type(torch.float32), result.uv * 255.0)
            ).type(torch.uint8)
            self.visualize_iuv_arr(context, iuv_array.cpu().numpy(), boxes_xywh[i])
        return self.context_to_image_bgr(context)

    def create_visualization_context(self, image_bgr: Image):
        return image_bgr

    def visualize_iuv_arr(self, context, iuv_arr: np.ndarray, bbox_xywh) -> None:
        pass

    def context_to_image_bgr(self, context):
        return context

    def get_image_bgr_from_context(self, context):
        return context


class DensePoseMaskedColormapResultsVisualizer(DensePoseResultsVisualizer):
    def __init__(
        self,
        data_extractor,
        segm_extractor,
        inplace=True,
        cmap=cv2.COLORMAP_PARULA,
        alpha=0.7,
        val_scale=1.0,
        **kwargs,
    ):
        self.mask_visualizer = MatrixVisualizer(
            inplace=inplace, cmap=cmap, val_scale=val_scale, alpha=alpha
        )
        self.data_extractor = data_extractor
        self.segm_extractor = segm_extractor

    def visualize_iuv_arr(self, context, iuv_arr: np.ndarray, bbox_xywh) -> None:
        image_bgr = self.get_image_bgr_from_context(context)
        matrix = self.data_extractor(iuv_arr)
        mask = (self.segm_extractor(iuv_arr) > 0).astype(np.uint8)
        self.mask_visualizer.visualize(image_bgr, mask, matrix, bbox_xywh)


def _extract_i_from_iuvarr(iuv_arr):
    return iuv_arr[0, :, :]


def _extract_u_from_iuvarr(iuv_arr):
    return iuv_arr[1, :, :]


def _extract_v_from_iuvarr(iuv_arr):
    return iuv_arr[2, :, :]


class DensePoseResultsMplContourVisualizer(DensePoseResultsVisualizer):
    def __init__(self, levels=10, **kwargs):
        self.levels = levels
        self.plot_args = kwargs

    def create_visualization_context(self, image_bgr: Image):
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

        dpi = 100
        height, width = image_bgr.shape[:2]
        fig = plt.figure(figsize=(float(width) / dpi, float(height) / dpi), dpi=dpi)
        plt.axes([0, 0, 1, 1])
        plt.axis("off")
        context = {"image_bgr": image_bgr, "fig": fig, "canvas": FigureCanvas(fig)}
        plt.imshow(image_bgr[:, :, ::-1], extent=(0, width, height, 0))
        return context

    def context_to_image_bgr(self, context):
        fig = context["fig"]
        w, h = map(int, fig.get_size_inches() * fig.get_dpi())
        canvas = context["canvas"]
        canvas.draw()
        image_rgb = np.fromstring(canvas.tostring_rgb(), dtype="uint8").reshape(h, w, 3)
        return image_rgb[:, :, ::-1].copy()

    def visualize_iuv_arr(self, context, iuv_arr: np.ndarray, bbox_xywh: Boxes) -> None:
        import matplotlib.pyplot as plt

        x, y, w, h = bbox_xywh[:4]
        extent = (x, x + w, y, y + h)
        for extractor in (_extract_u_from_iuvarr, _extract_v_from_iuvarr):
            values = extractor(iuv_arr).astype(float) / 255.0
            plt.contour(values, self.levels, extent=extent, **self.plot_args)


# Marching squares: the cell edges (Left, Top, Bottom, Right) joined by each contour line of a
# cell whose corner code is the key. Corner bits: 1 top left, 2 bottom left, 4 bottom right,
# 8 top right.
_CONTOUR_LINES = {
    1: ["LT"],
    2: ["LB"],
    3: ["TB"],
    4: ["BR"],
    5: ["LB", "TR"],
    6: ["LR"],
    7: ["TR"],
    8: ["TR"],
    9: ["LR"],
    10: ["TL", "BR"],
    11: ["BR"],
    12: ["TB"],
    13: ["LB"],
    14: ["LT"],
}


class DensePoseResultsCustomContourVisualizer(DensePoseResultsVisualizer):
    """Draws contour lines of U and V, found by marching squares, with OpenCV."""

    def __init__(self, levels=10, **kwargs):
        if isinstance(levels, int):
            levels = np.linspace(0, 1, levels)
        self.levels = levels
        self.linewidths = kwargs.get("linewidths", [1] * len(levels))
        self.plot_args = kwargs
        img_colors_bgr = cv2.applyColorMap((levels * 255).astype(np.uint8), cv2.COLORMAP_PARULA)
        self.level_colors_bgr = [[int(v) for v in color.ravel()] for color in img_colors_bgr]

    def visualize_iuv_arr(self, context, iuv_arr: np.ndarray, bbox_xywh: Boxes) -> None:
        image_bgr = self.get_image_bgr_from_context(context)
        segm = _extract_i_from_iuvarr(iuv_arr)
        for extractor in (_extract_u_from_iuvarr, _extract_v_from_iuvarr):
            self._contours(image_bgr, extractor(iuv_arr).astype(float) / 255.0, segm, bbox_xywh)

    def _contours(self, image_bgr, arr, segm, bbox_xywh):
        x0, y0, w, h = bbox_xywh
        x1 = x0 + w
        y1 = y0 + h

        def corner_codes(a):
            return a[:-1, :-1] + a[1:, :-1] * 2 + a[1:, 1:] * 4 + a[:-1, 1:] * 8

        for part_idx in range(1, DensePoseDataRelative.N_PART_LABELS + 1):
            mask = segm == part_idx
            if not np.any(mask):
                continue
            arr_min = np.amin(arr[mask])
            arr_max = np.amax(arr[mask])
            I, J = np.nonzero(mask)
            i0, i1 = np.amin(I), np.amax(I) + 1
            j0, j1 = np.amin(J), np.amax(J) + 1
            if (j1 == j0 + 1) or (i1 == i0 + 1):
                continue
            bin_mask_codes = corner_codes(mask[i0:i1, j0:j1])
            for level_idx, level in enumerate(self.levels):
                if (level < arr_min) or (level > arr_max):
                    continue
                bin_codes = corner_codes(arr[i0:i1, j0:j1] >= level)
                cells = (bin_codes != 0) & (bin_codes != 15) & (bin_mask_codes != 0)
                for i, j in zip(*np.nonzero(cells)):
                    for line in self._cell_lines(arr, level, bin_codes[i, j], i + i0, j + j0):
                        pt0, pt1 = [
                            (int(x0 + x * (x1 - x0)), int(y0 + y * (y1 - y0))) for x, y in line
                        ]
                        cv2.line(
                            image_bgr,
                            pt0,
                            pt1,
                            self.level_colors_bgr[level_idx],
                            self.linewidths[level_idx],
                        )

    @staticmethod
    def _cell_lines(arr, v, bin_code, i, j):
        """Lines of the level `v` in the cell at (i, j): pairs of (x, y) points, relative to `arr`."""
        v0, v1, v2, v3 = arr[i, j], arr[i + 1, j], arr[i + 1, j + 1], arr[i, j + 1]
        Nh, Nw = arr.shape[0] - 1, arr.shape[1] - 1
        x0i = float(j) / Nw
        y0j = float(i) / Nh
        He = 1.0 / Nh
        We = 1.0 / Nw

        def crossing(edge):
            if edge == "L":
                return (x0i, y0j + (v - v0) / (v1 - v0) * He)
            if edge == "T":
                return (x0i + (v - v0) / (v3 - v0) * We, y0j)
            if edge == "B":
                return (x0i + (v - v1) / (v2 - v1) * We, y0j + He)
            return (x0i + We, y0j + (v - v3) / (v2 - v3) * He)

        return [(crossing(a), crossing(b)) for a, b in _CONTOUR_LINES.get(int(bin_code), [])]


try:
    import matplotlib

    matplotlib.use("Agg")
    DensePoseResultsContourVisualizer = DensePoseResultsMplContourVisualizer
except ModuleNotFoundError:
    logging.getLogger(__name__).warning(
        "Could not import matplotlib, using custom contour visualizer"
    )
    DensePoseResultsContourVisualizer = DensePoseResultsCustomContourVisualizer


class DensePoseResultsFineSegmentationVisualizer(DensePoseMaskedColormapResultsVisualizer):
    def __init__(self, inplace=True, cmap=cv2.COLORMAP_PARULA, alpha=0.7, **kwargs):
        super().__init__(
            _extract_i_from_iuvarr,
            _extract_i_from_iuvarr,
            inplace,
            cmap,
            alpha,
            val_scale=255.0 / DensePoseDataRelative.N_PART_LABELS,
            **kwargs,
        )


class DensePoseResultsUVisualizer(DensePoseMaskedColormapResultsVisualizer):
    def __init__(self, inplace=True, cmap=cv2.COLORMAP_PARULA, alpha=0.7, **kwargs):
        super().__init__(
            _extract_u_from_iuvarr, _extract_i_from_iuvarr, inplace, cmap, alpha, val_scale=1.0, **kwargs
        )


class DensePoseResultsVVisualizer(DensePoseMaskedColormapResultsVisualizer):
    def __init__(self, inplace=True, cmap=cv2.COLORMAP_PARULA, alpha=0.7, **kwargs):
        super().__init__(
            _extract_v_from_iuvarr, _extract_i_from_iuvarr, inplace, cmap, alpha, val_scale=1.0, **kwargs
        )
