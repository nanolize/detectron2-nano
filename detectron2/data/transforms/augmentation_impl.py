# -*- coding: utf-8 -*-
# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
import sys
from typing import Tuple
import torch
from fvcore.transforms.transform import (
    BlendTransform,
    CropTransform,
    HFlipTransform,
    NoOpTransform,
    PadTransform,
    Transform,
    TransformList,
    VFlipTransform,
)
from PIL import Image

from detectron2.structures.boxes import Boxes, pairwise_iou

from .augmentation import Augmentation, _transform_to_aug
from .transform import ExtentTransform, ResizeTransform, RotationTransform

__all__ = [
    "FixedSizeCrop",
    "RandomApply",
    "RandomBrightness",
    "RandomContrast",
    "RandomCrop",
    "RandomExtent",
    "RandomFlip",
    "RandomSaturation",
    "RandomLighting",
    "RandomRotation",
    "Resize",
    "ResizeScale",
    "ResizeShortestEdge",
    "RandomCrop_CategoryAreaConstraint",
    "RandomResize",
    "MinIoURandomCrop",
]


def _check_sample_style(sample_style):
    assert sample_style in ["range", "choice"], sample_style
    return sample_style == "range"


class RandomApply(Augmentation):
    def __init__(self, tfm_or_aug, prob=0.5):
        super().__init__()
        self.aug = _transform_to_aug(tfm_or_aug)
        assert 0.0 <= prob <= 1.0, f"Probablity must be between 0.0 and 1.0 (given: {prob})"
        self.prob = prob

    def get_transform(self, *args):
        if self._rand_range() < self.prob:
            return self.aug.get_transform(*args)
        return NoOpTransform()

    def __call__(self, aug_input):
        if self._rand_range() < self.prob:
            return self.aug(aug_input)
        return NoOpTransform()


class RandomFlip(Augmentation):
    def __init__(self, prob=0.5, *, horizontal=True, vertical=False):
        super().__init__()
        if horizontal and vertical:
            raise ValueError("Cannot do both horiz and vert. Please use two Flip instead.")
        if not horizontal and not vertical:
            raise ValueError("At least one of horiz or vert has to be True!")
        self.prob, self.horizontal, self.vertical = prob, horizontal, vertical

    def get_transform(self, image):
        h, w = image.shape[:2]
        if self._rand_range() >= self.prob:
            return NoOpTransform()
        return HFlipTransform(w) if self.horizontal else VFlipTransform(h)


class Resize(Augmentation):
    def __init__(self, shape, interp=Image.BILINEAR):
        """shape is (h, w), or one int for both."""
        self.shape = (shape, shape) if isinstance(shape, int) else tuple(shape)
        self.interp = interp

    def get_transform(self, image):
        return ResizeTransform(
            image.shape[0], image.shape[1], self.shape[0], self.shape[1], self.interp
        )


class ResizeShortestEdge(Augmentation):
    @torch.jit.unused
    def __init__(
        self, short_edge_length, max_size=sys.maxsize, sample_style="range", interp=Image.BILINEAR
    ):
        """With "range" the short edge is drawn from [min, max] of short_edge_length, with
        "choice" it is one of its values; a drawn size of 0 leaves the image as it is."""
        super().__init__()
        self.is_range = _check_sample_style(sample_style)
        if isinstance(short_edge_length, int):
            short_edge_length = (short_edge_length, short_edge_length)
        if self.is_range:
            assert len(short_edge_length) == 2, (
                "short_edge_length must be two values using 'range' sample style."
                f" Got {short_edge_length}!"
            )
        self.short_edge_length, self.max_size = short_edge_length, max_size
        self.sample_style, self.interp = sample_style, interp

    @torch.jit.unused
    def get_transform(self, image):
        h, w = image.shape[:2]
        if self.is_range:
            lo, hi = self.short_edge_length
            size = np.random.randint(lo, hi + 1)
        else:
            size = np.random.choice(self.short_edge_length)
        if size == 0:
            return NoOpTransform()
        return ResizeTransform(
            h, w, *ResizeShortestEdge.get_output_shape(h, w, size, self.max_size), self.interp
        )

    @staticmethod
    def get_output_shape(
        oldh: int, oldw: int, short_edge_length: int, max_size: int
    ) -> Tuple[int, int]:
        scale = short_edge_length * 1.0 / min(oldh, oldw)
        if oldh < oldw:
            newh, neww = short_edge_length * 1.0, scale * oldw
        else:
            newh, neww = scale * oldh, short_edge_length * 1.0
        longest = max(newh, neww)
        if longest > max_size:
            shrink = max_size * 1.0 / longest
            newh, neww = newh * shrink, neww * shrink
        return (int(newh + 0.5), int(neww + 0.5))


class ResizeScale(Augmentation):
    def __init__(
        self,
        min_scale: float,
        max_scale: float,
        target_height: int,
        target_width: int,
        interp: int = Image.BILINEAR,
    ):
        super().__init__()
        self.min_scale, self.max_scale = min_scale, max_scale
        self.target_height, self.target_width, self.interp = target_height, target_width, interp

    def _get_resize(self, image: np.ndarray, scale: float) -> Transform:
        h, w = image.shape[:2]
        # The scaled target box bounds the output, which keeps the input's aspect ratio.
        ratio = np.minimum(self.target_height * scale / h, self.target_width * scale / w)
        new_h, new_w = np.round(np.multiply((h, w), ratio)).astype(int)
        return ResizeTransform(h, w, int(new_h), int(new_w), self.interp)

    def get_transform(self, image: np.ndarray) -> Transform:
        return self._get_resize(image, np.random.uniform(self.min_scale, self.max_scale))


class RandomRotation(Augmentation):
    def __init__(self, angle, expand=True, center=None, sample_style="range", interp=None):
        """center is relative to the image size ((0, 0) top left, (1, 1) bottom right): with
        "range" a pair of such corners to draw between, with "choice" a list of centers."""
        super().__init__()
        self.is_range = _check_sample_style(sample_style)
        if isinstance(angle, (float, int)):
            angle = (angle, angle)
        if center is not None and isinstance(center[0], (float, int)):
            center = (center, center)
        self.angle, self.expand, self.center = angle, expand, center
        self.sample_style, self.interp = sample_style, interp

    def get_transform(self, image):
        h, w = image.shape[:2]
        center = None
        if self.is_range:
            angle = np.random.uniform(self.angle[0], self.angle[1])
            if self.center is not None:
                (x0, y0), (x1, y1) = self.center
                center = (np.random.uniform(x0, x1), np.random.uniform(y0, y1))
        else:
            angle = np.random.choice(self.angle)
            if self.center is not None:
                center = np.random.choice(self.center)
        if center is not None:
            center = (w * center[0], h * center[1])
        if angle % 360 == 0:
            return NoOpTransform()
        return RotationTransform(h, w, angle, expand=self.expand, center=center, interp=self.interp)


class FixedSizeCrop(Augmentation):
    def __init__(
        self,
        crop_size: Tuple[int],
        pad: bool = True,
        pad_value: float = 128.0,
        seg_pad_value: int = 255,
    ):
        """crop_size is (h, w); smaller images are padded at the bottom right when pad is set."""
        super().__init__()
        self.crop_size, self.pad = crop_size, pad
        self.pad_value, self.seg_pad_value = pad_value, seg_pad_value

    def _get_crop(self, image: np.ndarray) -> Transform:
        in_h, in_w = image.shape[:2]
        out_h, out_w = self.crop_size
        room = np.maximum(np.subtract((in_h, in_w), (out_h, out_w)), 0)
        top, left = np.round(room * np.random.uniform(0.0, 1.0)).astype(int)
        return CropTransform(left, top, out_w, out_h, in_w, in_h)

    def _get_pad(self, image: np.ndarray) -> Transform:
        size = image.shape[:2]
        pad_h, pad_w = np.maximum(np.subtract(self.crop_size, size), 0)
        kept_h, kept_w = np.minimum(size, self.crop_size)
        return PadTransform(0, 0, pad_w, pad_h, kept_w, kept_h, self.pad_value, self.seg_pad_value)

    def get_transform(self, image: np.ndarray) -> TransformList:
        tfms = [self._get_crop(image)]
        if self.pad:
            tfms.append(self._get_pad(image))
        return TransformList(tfms)


class RandomCrop(Augmentation):
    def __init__(self, crop_type: str, crop_size):
        """crop_size is (h, w): fractions of the image for the relative types (a lower bound
        for "relative_range"), pixels for "absolute", and (min, max) of both sides for
        "absolute_range"."""
        super().__init__()
        assert crop_type in ["relative_range", "relative", "absolute", "absolute_range"]
        self.crop_type, self.crop_size = crop_type, crop_size

    def get_transform(self, image):
        h, w = image.shape[:2]
        croph, cropw = self.get_crop_size((h, w))
        assert h >= croph and w >= cropw, "Shape computation in {} has bugs.".format(self)
        h0 = np.random.randint(h - croph + 1)
        w0 = np.random.randint(w - cropw + 1)
        return CropTransform(w0, h0, cropw, croph)

    def get_crop_size(self, image_size):
        h, w = image_size
        kind, size = self.crop_type, self.crop_size
        if kind == "absolute":
            return (min(size[0], h), min(size[1], w))
        if kind == "absolute_range":
            assert size[0] <= size[1]
            ch = np.random.randint(min(h, size[0]), min(h, size[1]) + 1)
            cw = np.random.randint(min(w, size[0]), min(w, size[1]) + 1)
            return ch, cw
        if kind == "relative":
            ch, cw = size
        elif kind == "relative_range":
            size = np.asarray(size, dtype=np.float32)
            ch, cw = size + np.random.rand(2) * (1 - size)
        else:
            raise NotImplementedError("Unknown crop type {}".format(kind))
        return int(h * ch + 0.5), int(w * cw + 0.5)


class RandomCrop_CategoryAreaConstraint(Augmentation):
    def __init__(
        self,
        crop_type: str,
        crop_size,
        single_category_max_area: float = 1.0,
        ignored_category: int = None,
    ):
        self.crop_aug = RandomCrop(crop_type, crop_size)
        self.crop_type, self.crop_size = crop_type, crop_size
        self.single_category_max_area = single_category_max_area
        self.ignored_category = ignored_category

    def get_transform(self, image, sem_seg):
        if self.single_category_max_area >= 1.0:
            return self.crop_aug.get_transform(image)
        h, w = sem_seg.shape
        # Up to ten draws for a crop in which no one category fills more than the allowed share.
        for _ in range(10):
            ch, cw = self.crop_aug.get_crop_size((h, w))
            y0 = np.random.randint(h - ch + 1)
            x0 = np.random.randint(w - cw + 1)
            labels, cnt = np.unique(sem_seg[y0 : y0 + ch, x0 : x0 + cw], return_counts=True)
            if self.ignored_category is not None:
                cnt = cnt[labels != self.ignored_category]
            if len(cnt) > 1 and np.max(cnt) < np.sum(cnt) * self.single_category_max_area:
                break
        return CropTransform(x0, y0, cw, ch)


class RandomExtent(Augmentation):
    def __init__(self, scale_range, shift_range):
        """scale_range is (min, max) of the crop's size relative to the image; shift_range is
        (x, y), the width of the range the crop's center is drawn from, relative to the image."""
        super().__init__()
        self.scale_range, self.shift_range = scale_range, shift_range

    def get_transform(self, image):
        h, w = image.shape[:2]
        rect = np.array([-0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h])
        rect *= np.random.uniform(self.scale_range[0], self.scale_range[1])
        shift_x = self.shift_range[0] * w * (np.random.rand() - 0.5)
        shift_y = self.shift_range[1] * h * (np.random.rand() - 0.5)
        rect += [shift_x, shift_y, shift_x, shift_y]
        rect += [0.5 * w, 0.5 * h, 0.5 * w, 0.5 * h]
        x0, y0, x1, y1 = rect
        return ExtentTransform(src_rect=(x0, y0, x1, y1), output_size=(int(y1 - y0), int(x1 - x0)))


def _random_blend(aug, src_image):
    w = np.random.uniform(aug.intensity_min, aug.intensity_max)
    return BlendTransform(src_image=src_image, src_weight=1 - w, dst_weight=w)


class RandomContrast(Augmentation):
    def __init__(self, intensity_min, intensity_max):
        super().__init__()
        self.intensity_min, self.intensity_max = intensity_min, intensity_max

    def get_transform(self, image):
        return _random_blend(self, image.mean())


class RandomBrightness(Augmentation):
    def __init__(self, intensity_min, intensity_max):
        super().__init__()
        self.intensity_min, self.intensity_max = intensity_min, intensity_max

    def get_transform(self, image):
        return _random_blend(self, 0)


class RandomSaturation(Augmentation):
    def __init__(self, intensity_min, intensity_max):
        super().__init__()
        self.intensity_min, self.intensity_max = intensity_min, intensity_max

    def get_transform(self, image):
        assert image.shape[-1] == 3, "RandomSaturation only works on RGB images"
        return _random_blend(self, image.dot([0.299, 0.587, 0.114])[:, :, np.newaxis])


class RandomLighting(Augmentation):
    def __init__(self, scale):
        """scale is the standard deviation of the weights of the ImageNet RGB principal
        components that are added to the image."""
        super().__init__()
        self.scale = scale
        self.eigen_vecs = np.array(
            [[-0.5675, 0.7192, 0.4009], [-0.5808, -0.0045, -0.8140], [-0.5836, -0.6948, 0.4203]]
        )
        self.eigen_vals = np.array([0.2175, 0.0188, 0.0045])

    def get_transform(self, image):
        assert image.shape[-1] == 3, "RandomLighting only works on RGB images"
        weights = np.random.normal(scale=self.scale, size=3)
        return BlendTransform(
            src_image=self.eigen_vecs.dot(weights * self.eigen_vals), src_weight=1.0, dst_weight=1.0
        )


class RandomResize(Augmentation):
    def __init__(self, shape_list, interp=Image.BILINEAR):
        self.shape_list, self.interp = shape_list, interp

    def get_transform(self, image):
        h, w = self.shape_list[np.random.randint(low=0, high=len(self.shape_list))]
        return ResizeTransform(image.shape[0], image.shape[1], h, w, self.interp)


class MinIoURandomCrop(Augmentation):
    def __init__(
        self,
        min_ious=(0.1, 0.3, 0.5, 0.7, 0.9),
        min_crop_size=0.3,
        mode_trials=1000,
        crop_trials=50,
    ):
        self.min_ious = min_ious
        # A drawn 1 keeps the image whole, 0 accepts any crop.
        self.sample_mode = (1, *min_ious, 0)
        self.min_crop_size = min_crop_size
        self.mode_trials = mode_trials
        self.crop_trials = crop_trials

    def get_transform(self, image, boxes):
        """boxes are XYXY, shape (N, 4). Gives None when no trial finds a crop."""
        if boxes is None:
            return NoOpTransform()
        h, w, _ = image.shape
        for _ in range(self.mode_trials):
            self.mode = min_iou = np.random.choice(self.sample_mode)
            if min_iou == 1:
                return NoOpTransform()
            for _ in range(self.crop_trials):
                new_w = np.random.uniform(self.min_crop_size * w, w)
                new_h = np.random.uniform(self.min_crop_size * h, h)
                if not 0.5 <= new_h / new_w <= 2:
                    continue
                left = np.random.uniform(w - new_w)
                top = np.random.uniform(h - new_h)
                x0, y0, x1, y1 = int(left), int(top), int(left + new_w), int(top + new_h)
                if x1 == x0 or y1 == y0:
                    continue
                overlaps = pairwise_iou(
                    Boxes(np.array([[x0, y0, x1, y1]])), Boxes(boxes.reshape(-1, 4))
                ).reshape(-1)
                if len(overlaps) > 0:
                    if overlaps.min() < min_iou:
                        continue
                    cx, cy = ((boxes[:, :2] + boxes[:, 2:]) / 2).T
                    if not ((cx > x0) & (cy > y0) & (cx < x1) & (cy < y1)).any():
                        continue
                return CropTransform(int(left), int(top), int(new_w), int(new_h))
