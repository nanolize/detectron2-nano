import colorsys
import math
from enum import Enum, unique

import cv2
import matplotlib as mpl
import matplotlib.colors as mplc
import matplotlib.figure as mplfigure
import numpy as np
import pycocotools.mask as mask_util
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image

from detectron2.data.catalog import MetadataCatalog
from detectron2.structures.boxes import Boxes, BoxMode
from detectron2.structures.keypoints import Keypoints
from detectron2.structures.masks import BitMasks, PolygonMasks
from detectron2.structures.rotated_boxes import RotatedBoxes
from detectron2.utils.file_io import PathManager

from .colormap import random_color

__all__ = ["ColorMode", "VisImage", "Visualizer"]


_SMALL_OBJECT_AREA_THRESH = 1000
_LARGE_MASK_AREA_THRESH = 120000
_OFF_WHITE = (1.0, 1.0, 240.0 / 255)
_RED = (1.0, 0, 0)

_KEYPOINT_THRESHOLD = 0.05


@unique
class ColorMode(Enum):
    # a random color per instance, masks overlaid with low opacity
    IMAGE = 0
    # instances of a category get similar colors (metadata.thing_colors), with high opacity
    SEGMENTATION = 1
    # like IMAGE, with everything outside the predicted masks in gray-scale
    IMAGE_BW = 2


def _unit_color(color):
    return [x / 255 for x in color]


class GenericMask:
    """A mask given as COCO RLE dict, list of polygons [x, y, x, y, ...] or binary (H, W) array."""

    def __init__(self, mask_or_polygons, height, width):
        self._mask = self._polygons = self._has_holes = None
        self.height = height
        self.width = width

        m = mask_or_polygons
        if isinstance(m, dict):
            assert "counts" in m and "size" in m
            if isinstance(m["counts"], list):  # uncompressed RLE
                h, w = m["size"]
                assert h == height and w == width
                m = mask_util.frPyObjects(m, h, w)
            self._mask = mask_util.decode(m)[:, :]
        elif isinstance(m, list):
            self._polygons = [np.asarray(x).reshape(-1) for x in m]
        elif isinstance(m, np.ndarray):
            assert m.shape[1] != 2, m.shape
            assert m.shape == (
                height,
                width,
            ), f"mask shape: {m.shape}, target dims: {height}, {width}"
            self._mask = m.astype("uint8")
        else:
            raise ValueError("GenericMask cannot handle object {} of type '{}'".format(m, type(m)))

    @property
    def mask(self):
        if self._mask is None:
            self._mask = self.polygons_to_mask(self._polygons)
        return self._mask

    @property
    def polygons(self):
        if self._polygons is None:
            self._polygons, self._has_holes = self.mask_to_polygons(self._mask)
        return self._polygons

    @property
    def has_holes(self):
        if self._has_holes is None:
            if self._mask is not None:
                self._polygons, self._has_holes = self.mask_to_polygons(self._mask)
            else:
                self._has_holes = False  # polygons cannot describe holes
        return self._has_holes

    def mask_to_polygons(self, mask):
        mask = np.ascontiguousarray(mask)
        res = cv2.findContours(mask.astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        hierarchy = res[-1]
        if hierarchy is None:
            return [], False
        has_holes = (hierarchy.reshape(-1, 4)[:, 3] >= 0).sum() > 0
        # +0.5 moves the integer pixel indices of OpenCV to pixel centers
        polygons = [x.flatten() + 0.5 for x in res[-2] if x.size >= 6]
        return polygons, has_holes

    def _rle(self, polygons):
        return mask_util.merge(mask_util.frPyObjects(polygons, self.height, self.width))

    def polygons_to_mask(self, polygons):
        return mask_util.decode(self._rle(polygons))[:, :]

    def area(self):
        return self.mask.sum()

    def bbox(self):
        """XYXY"""
        bbox = mask_util.toBbox(self._rle(self.polygons))
        bbox[2] += bbox[0]
        bbox[3] += bbox[1]
        return bbox


class _PanopticPrediction:
    """A panoptic segmentation, (H, W) tensor of segment ids; segments are ordered by area."""

    def __init__(self, panoptic_seg, segments_info, metadata=None):
        if segments_info is None:
            assert metadata is not None
            # ids are category_id * label_divisor + instance_id, and -1 is void
            thing_ids = metadata.thing_dataset_id_to_contiguous_id.values()
            segments_info = [
                {
                    "id": int(label),
                    "category_id": int(label // metadata.label_divisor),
                    "isthing": bool(label // metadata.label_divisor in thing_ids),
                }
                for label in np.unique(panoptic_seg.numpy())
                if label != -1
            ]

        self._seg = panoptic_seg
        self._sinfo = {s["id"]: s for s in segments_info}
        segment_ids, areas = torch.unique(panoptic_seg, sorted=True, return_counts=True)
        areas = areas.numpy()
        sorted_idxs = np.argsort(-areas)
        self._seg_ids, self._seg_areas = segment_ids[sorted_idxs].tolist(), areas[sorted_idxs]
        for sid, area in zip(self._seg_ids, self._seg_areas):
            if sid in self._sinfo:
                self._sinfo[sid]["area"] = float(area)

    def non_empty_mask(self):
        empty_ids = [sid for sid in self._seg_ids if sid not in self._sinfo]
        if not empty_ids:
            return np.zeros(self._seg.shape, dtype=np.uint8)
        assert (
            len(empty_ids) == 1
        ), ">1 ids corresponds to no labels. This is currently not supported"
        return (self._seg != empty_ids[0]).numpy().astype(bool)

    def _masks(self, isthing):
        for sid in self._seg_ids:
            sinfo = self._sinfo.get(sid)
            if sinfo is not None and bool(sinfo["isthing"]) == isthing:
                yield (self._seg == sid).numpy().astype(bool), sinfo

    def semantic_masks(self):
        return self._masks(False)

    def instance_masks(self):
        return ((mask, sinfo) for mask, sinfo in self._masks(True) if mask.sum() > 0)


def _create_text_labels(classes, scores, class_names, is_crowd=None):
    """Labels like "name 90%|crowd"; None without classes and scores."""
    labels = None
    if classes is not None:
        named = class_names is not None and len(class_names) > 0
        labels = [class_names[i] if named else str(i) for i in classes]
    if scores is not None:
        percents = ["{:.0f}%".format(s * 100) for s in scores]
        labels = percents if labels is None else [f"{l} {p}" for l, p in zip(labels, percents)]
    if labels is not None and is_crowd is not None:
        labels = [l + ("|crowd" if crowd else "") for l, crowd in zip(labels, is_crowd)]
    return labels


class VisImage:
    def __init__(self, img, scale=1.0):
        """img: RGB (H, W, 3) array in [0, 255]."""
        self.img = img
        self.scale = scale
        self.width, self.height = img.shape[1], img.shape[0]
        self._setup_figure(img)

    def _setup_figure(self, img):
        fig = mplfigure.Figure(frameon=False)
        self.dpi = fig.get_dpi()
        # the 1e-2 keeps matplotlib from truncating the size to one pixel less
        fig.set_size_inches(
            (self.width * self.scale + 1e-2) / self.dpi,
            (self.height * self.scale + 1e-2) / self.dpi,
        )
        self.canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.axis("off")
        self.fig = fig
        self.ax = ax
        self.reset_image(img)

    def reset_image(self, img):
        self.ax.imshow(
            img.astype("uint8"), extent=(0, self.width, self.height, 0), interpolation="nearest"
        )

    def save(self, filepath):
        self.fig.savefig(filepath)

    def get_image(self):
        """(H * scale, W * scale, 3) uint8 RGB"""
        s, (width, height) = self.canvas.print_to_buffer()
        img_rgba = np.frombuffer(s, dtype="uint8").reshape(height, width, 4)
        return img_rgba[:, :, :3].astype("uint8")


class Visualizer:

    def __init__(
        self, img_rgb, metadata=None, scale=1.0, instance_mode=ColorMode.IMAGE, font_size_scale=1.0
    ):
        """img_rgb: (H, W, C) RGB array in [0, 255]."""
        self.img = np.asarray(img_rgb).clip(0, 255).astype(np.uint8)
        if metadata is None:
            metadata = MetadataCatalog.get("__nonexist__")
        self.metadata = metadata
        self.output = VisImage(self.img, scale=scale)
        self.cpu_device = torch.device("cpu")

        self._default_font_size = (
            max(np.sqrt(self.output.height * self.output.width) // 90, 10 // scale)
            * font_size_scale
        )
        self._instance_mode = instance_mode
        self.keypoint_threshold = _KEYPOINT_THRESHOLD

    def _thing_colors(self, classes, jittering=True):
        colors = [_unit_color(self.metadata.thing_colors[c]) for c in classes]
        if jittering:
            return [self._jitter(c) for c in colors]
        return [tuple(mplc.to_rgb(c)) for c in colors]

    def draw_instance_predictions(self, predictions, jittering: bool = True):
        """jittering varies the class color per instance in SEGMENTATION mode."""

        def field(name):
            return predictions.get(name) if predictions.has(name) else None

        classes = field("pred_classes")
        if classes is not None:
            classes = classes.tolist()
        labels = _create_text_labels(
            classes, field("scores"), self.metadata.get("thing_classes", None)
        )
        masks = field("pred_masks")
        if masks is not None:
            masks = [
                GenericMask(x, self.output.height, self.output.width) for x in np.asarray(masks)
            ]

        colors = None
        alpha = 0.5
        if self._instance_mode == ColorMode.SEGMENTATION and self.metadata.get("thing_colors"):
            colors = self._thing_colors(classes, jittering)
            alpha = 0.8

        if self._instance_mode == ColorMode.IMAGE_BW:
            self.output.reset_image(
                self._create_grayscale_image(
                    (predictions.pred_masks.any(dim=0) > 0).numpy()
                    if predictions.has("pred_masks")
                    else None
                )
            )
            alpha = 0.3

        self.overlay_instances(
            masks=masks,
            boxes=field("pred_boxes"),
            labels=labels,
            keypoints=field("pred_keypoints"),
            assigned_colors=colors,
            alpha=alpha,
        )
        return self.output

    def draw_sem_seg(
        self,
        sem_seg,
        area_threshold=None,
        alpha=0.8,
        draw_text=True,
        edge_color=_OFF_WHITE,
    ):
        """sem_seg: (H, W) integer labels; segments below area_threshold are not drawn."""
        if isinstance(sem_seg, torch.Tensor):
            sem_seg = sem_seg.numpy()
        labels, areas = np.unique(sem_seg, return_counts=True)
        for label in labels[np.argsort(-areas).tolist()]:
            if not label < len(self.metadata.stuff_classes):
                continue
            try:
                mask_color = _unit_color(self.metadata.stuff_colors[int(label)])
            except (AttributeError, IndexError):
                mask_color = None
            self.draw_binary_mask(
                (sem_seg == label).astype(np.uint8),
                color=mask_color,
                edge_color=edge_color,
                text=self.metadata.stuff_classes[int(label)] if draw_text else None,
                alpha=alpha,
                area_threshold=area_threshold,
            )
        return self.output

    def _draw_stuff_segments(self, pred, alpha, area_threshold, edge_color=None):
        if self._instance_mode == ColorMode.IMAGE_BW:
            self.output.reset_image(self._create_grayscale_image(pred.non_empty_mask()))
        for mask, sinfo in pred.semantic_masks():
            category_idx = sinfo["category_id"]
            try:
                mask_color = _unit_color(self.metadata.stuff_colors[category_idx])
            except AttributeError:
                mask_color = None
            self.draw_binary_mask(
                mask,
                color=mask_color,
                edge_color=edge_color,
                text=self.metadata.stuff_classes[category_idx],
                alpha=alpha,
                area_threshold=area_threshold,
            )

    def draw_panoptic_seg(self, panoptic_seg, segments_info, area_threshold=None, alpha=0.7):
        """segments_info: dicts with "id", "category_id"; None: category = id // label_divisor."""
        pred = _PanopticPrediction(panoptic_seg, segments_info, self.metadata)
        self._draw_stuff_segments(pred, alpha, area_threshold, _OFF_WHITE)

        all_instances = list(pred.instance_masks())
        if not all_instances:
            return self.output
        masks, sinfo = list(zip(*all_instances))
        category_ids = [x["category_id"] for x in sinfo]
        try:
            scores = [x["score"] for x in sinfo]
        except KeyError:
            scores = None
        labels = _create_text_labels(
            category_ids, scores, self.metadata.thing_classes, [x.get("iscrowd", 0) for x in sinfo]
        )
        try:
            colors = self._thing_colors(category_ids)
        except AttributeError:
            colors = None
        self.overlay_instances(masks=masks, labels=labels, assigned_colors=colors, alpha=alpha)
        return self.output

    draw_panoptic_seg_predictions = draw_panoptic_seg  # the old name

    def draw_dataset_dict(self, dic):
        """dic: one image in detectron2's dataset format."""
        annos = dic.get("annotations", None)
        if annos:
            masks = keypts = colors = None
            if "segmentation" in annos[0]:
                masks = [x["segmentation"] for x in annos]
            if "keypoints" in annos[0]:
                keypts = np.array([x["keypoints"] for x in annos]).reshape(len(annos), -1, 3)
            boxes = [
                (
                    BoxMode.convert(x["bbox"], x["bbox_mode"], BoxMode.XYXY_ABS)
                    if len(x["bbox"]) == 4
                    else x["bbox"]
                )
                for x in annos
            ]
            category_ids = [x["category_id"] for x in annos]
            if self._instance_mode == ColorMode.SEGMENTATION and self.metadata.get("thing_colors"):
                colors = self._thing_colors(category_ids)
            labels = _create_text_labels(
                category_ids,
                scores=None,
                class_names=self.metadata.get("thing_classes", None),
                is_crowd=[x.get("iscrowd", 0) for x in annos],
            )
            self.overlay_instances(
                labels=labels, boxes=boxes, masks=masks, keypoints=keypts, assigned_colors=colors
            )

        sem_seg = dic.get("sem_seg", None)
        if sem_seg is None and "sem_seg_file_name" in dic:
            with PathManager.open(dic["sem_seg_file_name"], "rb") as f:
                sem_seg = np.asarray(Image.open(f), dtype="uint8")
        if sem_seg is not None:
            self.draw_sem_seg(sem_seg, area_threshold=0, alpha=0.5)

        pan_seg = dic.get("pan_seg", None)
        if pan_seg is None and "pan_seg_file_name" in dic:
            with PathManager.open(dic["pan_seg_file_name"], "rb") as f:
                pan_seg = np.asarray(Image.open(f))
                from panopticapi.utils import rgb2id

                pan_seg = rgb2id(pan_seg)
        if pan_seg is not None:
            self.draw_panoptic_seg(
                torch.tensor(pan_seg), dic["segments_info"], area_threshold=0, alpha=0.5
            )
        return self.output

    def _label_font_size(self, height):
        height_ratio = height / np.sqrt(self.output.height * self.output.width)
        return np.clip((height_ratio - 0.02) / 0.08 + 1, 1.2, 2) * 0.5 * self._default_font_size

    def overlay_instances(
        self,
        *,
        boxes=None,
        labels=None,
        masks=None,
        keypoints=None,
        assigned_colors=None,
        alpha=0.5,
    ):
        """boxes: Boxes or Nx4 XYXY array; RotatedBoxes or Nx5 (cx, cy, w, h, degrees): no masks.
        masks: PolygonMasks, BitMasks, or per instance polygons [x0, y0, ...], (H, W) array or RLE.
        keypoints: Keypoints or (N, K, 3) array of (x, y, visibility or score)."""
        num_instances = 0
        if boxes is not None:
            boxes = self._convert_boxes(boxes)
        if masks is not None:
            masks = self._convert_masks(masks)
        if keypoints is not None:
            keypoints = self._convert_keypoints(keypoints)
        for x in (boxes, masks, keypoints):
            if x is not None:
                if num_instances:
                    assert len(x) == num_instances
                else:
                    num_instances = len(x)
        if labels is not None:
            assert len(labels) == num_instances
        if assigned_colors is None:
            assigned_colors = [random_color(rgb=True, maximum=1) for _ in range(num_instances)]
        if num_instances == 0:
            return self.output
        if boxes is not None and boxes.shape[1] == 5:
            return self.overlay_rotated_instances(
                boxes=boxes, labels=labels, assigned_colors=assigned_colors
            )

        areas = None
        if boxes is not None:
            areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        elif masks is not None:
            areas = np.asarray([x.area() for x in masks])
        if areas is not None:
            order = np.argsort(-areas).tolist()
            boxes = boxes[order] if boxes is not None else None
            labels = [labels[k] for k in order] if labels is not None else None
            masks = [masks[k] for k in order] if masks is not None else None
            assigned_colors = [assigned_colors[k] for k in order]
            keypoints = keypoints[order] if keypoints is not None else None

        scale = self.output.scale
        for i in range(num_instances):
            color = assigned_colors[i]
            if boxes is not None:
                self.draw_box(boxes[i], edge_color=color)
            if masks is not None:
                for segment in masks[i].polygons:
                    self.draw_polygon(segment.reshape(-1, 2), color, alpha=alpha)
            if labels is None:
                continue

            if boxes is not None:
                x0, y0, x1, y1 = boxes[i]
                text_pos = (x0, y0)
                horiz_align = "left"
            elif masks is not None:
                if len(masks[i].polygons) == 0:
                    continue
                x0, y0, x1, y1 = masks[i].bbox()
                text_pos = np.median(masks[i].mask.nonzero(), axis=1)[::-1]
                horiz_align = "center"
            else:
                continue
            # the label of a small object goes beside it, not over it
            if (y1 - y0) * (x1 - x0) < _SMALL_OBJECT_AREA_THRESH * scale or y1 - y0 < 40 * scale:
                text_pos = (x1, y0) if y1 >= self.output.height - 5 else (x0, y1)
            self.draw_text(
                labels[i],
                text_pos,
                color=self._change_color_brightness(color, brightness_factor=0.7),
                horizontal_alignment=horiz_align,
                font_size=self._label_font_size(y1 - y0),
            )

        if keypoints is not None:
            for keypoints_per_instance in keypoints:
                self.draw_and_connect_keypoints(keypoints_per_instance)

        return self.output

    def overlay_rotated_instances(self, boxes=None, labels=None, assigned_colors=None):
        """boxes: Nx5 array (cx, cy, w, h, degrees)."""
        num_instances = len(boxes)
        if assigned_colors is None:
            assigned_colors = [random_color(rgb=True, maximum=1) for _ in range(num_instances)]
        if num_instances == 0:
            return self.output

        for k in np.argsort(-(boxes[:, 2] * boxes[:, 3])).tolist():
            self.draw_rotated_box_with_label(
                boxes[k],
                edge_color=assigned_colors[k],
                label=labels[k] if labels is not None else None,
            )
        return self.output

    def draw_and_connect_keypoints(self, keypoints):
        """keypoints: (K, 3) rows (x, y, probability) of one instance."""
        visible = {}
        keypoint_names = self.metadata.get("keypoint_names")
        for idx, (x, y, prob) in enumerate(keypoints):
            if prob > self.keypoint_threshold:
                self.draw_circle((x, y), color=_RED)
                if keypoint_names:
                    visible[keypoint_names[idx]] = (x, y)

        if self.metadata.get("keypoint_connection_rules"):
            for kp0, kp1, color in self.metadata.keypoint_connection_rules:
                if kp0 in visible and kp1 in visible:
                    x0, y0 = visible[kp0]
                    x1, y1 = visible[kp1]
                    self.draw_line([x0, x1], [y0, y1], color=tuple(x / 255.0 for x in color))

        # for person keypoints: nose to mid-shoulder and mid-shoulder to mid-hip
        def middle(a, b):
            if a in visible and b in visible:
                (ax, ay), (bx, by) = visible[a], visible[b]
                return (ax + bx) / 2, (ay + by) / 2

        mid_shoulder = middle("left_shoulder", "right_shoulder")
        if mid_shoulder is not None:
            for point in (visible.get("nose"), middle("left_hip", "right_hip")):
                if point is not None:
                    self.draw_line(
                        [point[0], mid_shoulder[0]], [point[1], mid_shoulder[1]], color=_RED
                    )
        return self.output

    def draw_text(
        self,
        text,
        position,
        *,
        font_size=None,
        color="g",
        horizontal_alignment="center",
        rotation=0,
    ):
        """rotation: degrees counter-clockwise."""
        if not font_size:
            font_size = self._default_font_size

        # the background is dark, so the text must not be
        color = np.maximum(list(mplc.to_rgb(color)), 0.2)
        color[np.argmax(color)] = max(0.8, np.max(color))

        x, y = position
        self.output.ax.text(
            x,
            y,
            text,
            size=font_size * self.output.scale,
            family="sans-serif",
            bbox={"facecolor": "black", "alpha": 0.8, "pad": 0.7, "edgecolor": "none"},
            verticalalignment="top",
            horizontalalignment=horizontal_alignment,
            color=color,
            zorder=10,
            rotation=rotation,
        )
        return self.output

    def draw_box(self, box_coord, alpha=0.5, edge_color="g", line_style="-"):
        x0, y0, x1, y1 = box_coord
        self.output.ax.add_patch(
            mpl.patches.Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=edge_color,
                linewidth=max(self._default_font_size / 4, 1) * self.output.scale,
                alpha=alpha,
                linestyle=line_style,
            )
        )
        return self.output

    def draw_rotated_box_with_label(
        self, rotated_box, alpha=0.5, edge_color="g", line_style="-", label=None
    ):
        """rotated_box: (cx, cy, w, h, degrees counter-clockwise)."""
        cnt_x, cnt_y, w, h, angle = rotated_box
        small = w * h < _SMALL_OBJECT_AREA_THRESH * self.output.scale
        linewidth = self._default_font_size / (6 if small else 3)

        theta = angle * math.pi / 180.0
        c = math.cos(theta)
        s = math.sin(theta)
        # x grows to the right and y downwards
        corners = [
            (s * yy + c * xx + cnt_x, c * yy - s * xx + cnt_y)
            for xx, yy in [(-w / 2, h / 2), (-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2)]
        ]
        for k in range(4):
            (xa, ya), (xb, yb) = corners[k], corners[(k + 1) % 4]
            self.draw_line(
                [xa, xb],
                [ya, yb],
                color=edge_color,
                linestyle="--" if k == 1 else line_style,
                linewidth=linewidth,
            )

        if label is not None:
            self.draw_text(
                label,
                corners[1],
                color=self._change_color_brightness(edge_color, brightness_factor=0.7),
                font_size=self._label_font_size(h),
                rotation=angle,
            )
        return self.output

    def draw_circle(self, circle_coord, color, radius=3):
        x, y = circle_coord
        self.output.ax.add_patch(
            mpl.patches.Circle(circle_coord, radius=radius, fill=True, color=color)
        )
        return self.output

    def draw_line(self, x_data, y_data, color, linestyle="-", linewidth=None):
        if linewidth is None:
            linewidth = self._default_font_size / 3
        self.output.ax.add_line(
            mpl.lines.Line2D(
                x_data,
                y_data,
                linewidth=max(linewidth, 1) * self.output.scale,
                color=color,
                linestyle=linestyle,
            )
        )
        return self.output

    def _draw_rgba_mask(self, color, alpha_mask):
        rgba = np.zeros(alpha_mask.shape[:2] + (4,), dtype="float32")
        rgba[:, :, :3] = color
        rgba[:, :, 3] = alpha_mask
        self.output.ax.imshow(rgba, extent=(0, self.output.width, self.output.height, 0))

    def draw_binary_mask(
        self, binary_mask, color=None, *, edge_color=None, text=None, alpha=0.5, area_threshold=10
    ):
        """binary_mask: (H, W) of 0/1; components smaller than area_threshold are not drawn."""
        if color is None:
            color = random_color(rgb=True, maximum=1)
        color = mplc.to_rgb(color)

        binary_mask = binary_mask.astype("uint8")  # for OpenCV
        mask = GenericMask(binary_mask, self.output.height, self.output.width)
        height, width = binary_mask.shape[:2]

        if mask.has_holes:
            # polygons cannot show holes
            self._draw_rgba_mask(color, (mask.mask == 1).astype("float32") * alpha)
            has_valid_segment = True
        else:
            has_valid_segment = False
            for segment in mask.polygons:
                area = mask_util.area(mask_util.frPyObjects([segment], height, width))
                if area < (area_threshold or 0):
                    continue
                has_valid_segment = True
                self.draw_polygon(
                    segment.reshape(-1, 2), color=color, edge_color=edge_color, alpha=alpha
                )

        if text is not None and has_valid_segment:
            self._draw_text_in_mask(
                binary_mask, text, self._change_color_brightness(color, brightness_factor=0.7)
            )
        return self.output

    def draw_soft_mask(self, soft_mask, color=None, *, text=None, alpha=0.5):
        """soft_mask: (H, W) floats in [0, 1]."""
        if color is None:
            color = random_color(rgb=True, maximum=1)
        color = mplc.to_rgb(color)
        self._draw_rgba_mask(color, soft_mask * alpha)

        if text is not None:
            self._draw_text_in_mask(
                (soft_mask > 0.5).astype("uint8"),
                text,
                self._change_color_brightness(color, brightness_factor=0.7),
            )
        return self.output

    def draw_polygon(self, segment, color, edge_color=None, alpha=0.5):
        """segment: Nx2 points."""
        if edge_color is None:
            if alpha > 0.8:
                edge_color = self._change_color_brightness(color, brightness_factor=-0.7)
            else:
                edge_color = color
        self.output.ax.add_patch(
            mpl.patches.Polygon(
                segment,
                fill=True,
                facecolor=mplc.to_rgb(color) + (alpha,),
                edgecolor=mplc.to_rgb(edge_color) + (1,),
                linewidth=max(self._default_font_size // 15 * self.output.scale, 1),
            )
        )
        return self.output

    def _jitter(self, color):
        color = mplc.to_rgb(color)
        vec = np.random.rand(3)
        vec = vec / np.linalg.norm(vec) * 0.5
        return tuple(np.clip(vec + color, 0, 1))

    def _create_grayscale_image(self, mask=None):
        img_bw = self.img.astype("f4").mean(axis=2)
        img_bw = np.stack([img_bw] * 3, axis=2)
        if mask is not None:
            img_bw[mask] = self.img[mask]
        return img_bw

    def _change_color_brightness(self, color, brightness_factor):
        """brightness_factor in [-1, 1]: the relative change of lightness."""
        assert brightness_factor >= -1.0 and brightness_factor <= 1.0
        hue, lightness, saturation = colorsys.rgb_to_hls(*mplc.to_rgb(color))
        lightness = min(max(lightness + brightness_factor * lightness, 0.0), 1.0)
        return tuple(np.clip(colorsys.hls_to_rgb(hue, lightness, saturation), 0.0, 1.0))

    def _convert_boxes(self, boxes):
        if isinstance(boxes, (Boxes, RotatedBoxes)):
            return boxes.tensor.detach().numpy()
        return np.asarray(boxes)

    def _convert_masks(self, masks_or_polygons):
        m = masks_or_polygons
        if isinstance(m, PolygonMasks):
            m = m.polygons
        if isinstance(m, BitMasks):
            m = m.tensor.numpy()
        if isinstance(m, torch.Tensor):
            m = m.numpy()
        return [
            x
            if isinstance(x, GenericMask) or x.__class__.__name__ == "GenericMask"
            else GenericMask(x, self.output.height, self.output.width)
            for x in m
        ]

    def _draw_text_in_mask(self, binary_mask, text, color):
        _num_cc, cc_labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, 8)
        if stats[1:, -1].size == 0:
            return
        largest_component_id = np.argmax(stats[1:, -1]) + 1
        for cid in range(1, _num_cc):
            if cid == largest_component_id or stats[cid, -1] > _LARGE_MASK_AREA_THRESH:
                center = np.median((cc_labels == cid).nonzero(), axis=1)[::-1]
                self.draw_text(text, center, color=color)

    def _convert_keypoints(self, keypoints):
        if isinstance(keypoints, Keypoints):
            keypoints = keypoints.tensor
        return np.asarray(keypoints)

    def get_output(self):
        return self.output
