# -*- coding: utf-8 -*-
# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
import torch
import torch.nn.functional as F
from fvcore.transforms.transform import (
    CropTransform,
    HFlipTransform,
    NoOpTransform,
    Transform,
    TransformList,
)
from PIL import Image

try:
    import cv2  # noqa
except ImportError:
    pass

__all__ = [
    "ExtentTransform",
    "ResizeTransform",
    "RotationTransform",
    "ColorTransform",
    "PILColorTransform",
]


def _via_pil(img, op):
    # PIL has no HxWx1 images: those pass through mode "L" and get their last axis back.
    single = img.ndim > 2 and img.shape[2] == 1
    pil = Image.fromarray(img[:, :, 0], mode="L") if single else Image.fromarray(img)
    out = np.asarray(op(pil))
    return np.expand_dims(out, -1) if single else out


class ExtentTransform(Transform):
    def __init__(self, src_rect, output_size, interp=Image.BILINEAR, fill=0):
        """src_rect is (x0, y0, x1, y1) in source pixels, output_size is (h, w)."""
        super().__init__()
        self.src_rect, self.output_size = src_rect, output_size
        self.interp, self.fill = interp, fill

    def apply_image(self, img, interp=None):
        h, w = self.output_size
        return _via_pil(
            img,
            lambda im: im.transform(
                size=(w, h),
                method=Image.EXTENT,
                data=self.src_rect,
                resample=interp or self.interp,
                fill=self.fill,
            ),
        )

    def apply_coords(self, coords):
        h, w = self.output_size
        x0, y0, x1, y1 = self.src_rect
        out = coords.astype(np.float32)
        for axis, lo, hi, size in ((0, x0, x1, w), (1, y0, y1, h)):
            col = out[:, axis]
            col -= 0.5 * (lo + hi)
            col *= size / (hi - lo)
            col += 0.5 * size
        return out

    def apply_segmentation(self, segmentation):
        return self.apply_image(segmentation, interp=Image.NEAREST)


class ResizeTransform(Transform):
    def __init__(self, h, w, new_h, new_w, interp=None):
        super().__init__()
        self.h, self.w, self.new_h, self.new_w = h, w, new_h, new_w
        self.interp = Image.BILINEAR if interp is None else interp

    def apply_image(self, img, interp=None):
        assert img.shape[:2] == (self.h, self.w)
        assert len(img.shape) <= 4
        if interp is None:
            interp = self.interp
        if img.dtype == np.uint8:
            return _via_pil(img, lambda im: im.resize((self.new_w, self.new_h), interp))
        # Other dtypes are resized by torch, as (H, W[, C[, N]]) -> NCHW and back.
        t = torch.from_numpy(np.ascontiguousarray(img))
        tail = list(t.shape[2:])
        t = t.view([self.h, self.w] + [1] * (4 - t.ndim) + tail).permute(2, 3, 0, 1)
        mode = {Image.NEAREST: "nearest", Image.BILINEAR: "bilinear", Image.BICUBIC: "bicubic"}[
            interp
        ]
        t = F.interpolate(
            t,
            (self.new_h, self.new_w),
            mode=mode,
            align_corners=None if mode == "nearest" else False,
        )
        return t.permute(2, 3, 0, 1).view([self.new_h, self.new_w] + tail).numpy()

    def apply_coords(self, coords):
        coords[:, 0] = coords[:, 0] * (self.new_w * 1.0 / self.w)
        coords[:, 1] = coords[:, 1] * (self.new_h * 1.0 / self.h)
        return coords

    def apply_segmentation(self, segmentation):
        return self.apply_image(segmentation, interp=Image.NEAREST)

    def inverse(self):
        return ResizeTransform(self.new_h, self.new_w, self.h, self.w, self.interp)


class RotationTransform(Transform):
    def __init__(self, h, w, angle, expand=True, center=None, interp=None):
        """angle is in degrees, counter-clockwise; center is (x, y) and defaults to the image
        center; with expand the output grows to the bounding box of the rotated image."""
        super().__init__()
        self.h, self.w, self.angle, self.expand = h, w, angle, expand
        self.image_center = np.array((w / 2, h / 2))
        self.center = self.image_center if center is None else center
        self.interp = cv2.INTER_LINEAR if interp is None else interp
        rad = np.deg2rad(angle)
        self.abs_cos, self.abs_sin = abs(np.cos(rad)), abs(np.sin(rad))
        self.bound_w, self.bound_h = w, h
        if expand:
            self.bound_w, self.bound_h = np.rint(
                [h * self.abs_sin + w * self.abs_cos, h * self.abs_cos + w * self.abs_sin]
            ).astype(int)
        self.rm_coords = self.create_rotation_matrix()
        # Pixel centers sit half a pixel off the coordinate grid.
        self.rm_image = self.create_rotation_matrix(offset=-0.5)

    def apply_image(self, img, interp=None):
        if len(img) == 0 or self.angle % 360 == 0:
            return img
        assert img.shape[:2] == (self.h, self.w)
        return cv2.warpAffine(
            img,
            self.rm_image,
            (self.bound_w, self.bound_h),
            flags=self.interp if interp is None else interp,
        )

    def apply_coords(self, coords):
        coords = np.asarray(coords, dtype=float)
        if len(coords) == 0 or self.angle % 360 == 0:
            return coords
        return cv2.transform(coords[:, np.newaxis, :], self.rm_coords)[:, 0, :]

    def apply_segmentation(self, segmentation):
        return self.apply_image(segmentation, interp=cv2.INTER_NEAREST)

    def create_rotation_matrix(self, offset=0):
        rm = cv2.getRotationMatrix2D(
            (self.center[0] + offset, self.center[1] + offset), self.angle, 1
        )
        if self.expand:
            moved = cv2.transform(self.image_center[None, None, :] + offset, rm)[0, 0, :]
            rm[:, 2] += np.array([self.bound_w / 2, self.bound_h / 2]) + offset - moved
        return rm

    def inverse(self):
        if not self.expand:
            raise NotImplementedError()
        back = RotationTransform(self.bound_h, self.bound_w, -self.angle, True, None, self.interp)
        return TransformList(
            [
                back,
                CropTransform(
                    (back.bound_w - self.w) // 2, (back.bound_h - self.h) // 2, self.w, self.h
                ),
            ]
        )


class ColorTransform(Transform):
    def __init__(self, op):
        if not callable(op):
            raise ValueError("op parameter should be callable")
        super().__init__()
        self.op = op

    def apply_image(self, img):
        return self.op(img)

    def apply_coords(self, coords):
        return coords

    def inverse(self):
        return NoOpTransform()

    def apply_segmentation(self, segmentation):
        return segmentation


class PILColorTransform(ColorTransform):
    def __init__(self, op):
        super().__init__(op)

    def apply_image(self, img):
        return np.asarray(super().apply_image(Image.fromarray(img)))


# Rotated boxes are (cx, cy, w, h, angle in degrees), modified in place.
def HFlip_rotated_box(transform, rotated_boxes):
    rotated_boxes[:, 0] = transform.width - rotated_boxes[:, 0]
    rotated_boxes[:, 4] = -rotated_boxes[:, 4]
    return rotated_boxes


def Resize_rotated_box(transform, rotated_boxes):
    sx = transform.new_w * 1.0 / transform.w
    sy = transform.new_h * 1.0 / transform.h
    theta = rotated_boxes[:, 4] * np.pi / 180.0
    cos, sin = np.cos(theta), np.sin(theta)
    rotated_boxes[:, 0] *= sx
    rotated_boxes[:, 1] *= sy
    rotated_boxes[:, 2] *= np.sqrt(np.square(sx * cos) + np.square(sy * sin))
    rotated_boxes[:, 3] *= np.sqrt(np.square(sx * sin) + np.square(sy * cos))
    rotated_boxes[:, 4] = np.arctan2(sx * sin, sy * cos) * 180 / np.pi
    return rotated_boxes


HFlipTransform.register_type("rotated_box", HFlip_rotated_box)
ResizeTransform.register_type("rotated_box", Resize_rotated_box)
NoOpTransform.register_type("rotated_box", lambda t, x: x)
