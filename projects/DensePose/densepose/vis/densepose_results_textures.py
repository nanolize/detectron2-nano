# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
from typing import Optional
import torch

from detectron2.data.detection_utils import read_image

from .densepose_results import DensePoseResultsVisualizer


def get_texture_atlas(path: Optional[str]) -> Optional[np.ndarray]:
    """Reads an 8 bit atlas image and swaps its color channels (an alpha channel is kept)."""
    if path is None:
        return None
    image = np.copy(read_image(path))
    image[:, :, :3] = image[:, :, 2::-1]
    return image


class DensePoseResultsVisualizerWithTexture(DensePoseResultsVisualizer):
    """
    Paints the body parts with a texture atlas: an image of 6 rows and 4 columns of N * N
    squares, one per part, column by column (the grid of DensePoseData/demo_data/
    texture_atlas_200.png in facebookresearch/DensePose). Within a square, x follows U and
    y follows 1 - V.
    """

    def __init__(self, texture_atlas, **kwargs):
        self.texture_atlas = texture_atlas
        self.body_part_size = texture_atlas.shape[0] // 6
        assert self.body_part_size == texture_atlas.shape[1] // 4

    def visualize(self, image_bgr, results_and_boxes_xywh):
        densepose_result, boxes_xywh = results_and_boxes_xywh
        if densepose_result is None or boxes_xywh is None:
            return image_bgr

        boxes_xywh = boxes_xywh.int().cpu().numpy()
        texture_image, alpha = self.get_texture()
        for i, result in enumerate(densepose_result):
            iuv_array = torch.cat((result.labels[None], result.uv.clamp(0, 1)))
            x, y, w, h = boxes_xywh[i]
            image_bgr[y : y + h, x : x + w] = self.generate_image_with_texture(
                texture_image, alpha, image_bgr[y : y + h, x : x + w], iuv_array.cpu().numpy()
            )
        return image_bgr

    def get_texture(self):
        """Returns the part textures [24, N, N, 3] and their alpha [24, N, N]."""
        N = self.body_part_size
        texture_image = np.zeros([24, N, N, self.texture_atlas.shape[-1]])
        for i in range(4):
            for j in range(6):
                texture_image[6 * i + j] = self.texture_atlas[
                    N * j : N * (j + 1), N * i : N * (i + 1), :
                ]
        if texture_image.shape[-1] == 4:
            alpha = texture_image[:, :, :, -1] / 255.0
            texture_image = texture_image[:, :, :, :3]
        else:
            alpha = texture_image.sum(axis=-1) > 0
        return texture_image, alpha

    def generate_image_with_texture(self, texture_image, alpha, bbox_image_bgr, iuv_array):
        I, U, V = iuv_array
        generated_image_bgr = bbox_image_bgr.copy()
        for part_id in range(1, 25):
            part = I == part_id
            x_index = (U[part] * (self.body_part_size - 1)).astype(int)
            y_index = ((1 - V[part]) * (self.body_part_size - 1)).astype(int)
            part_alpha = np.expand_dims(alpha[part_id - 1, y_index, x_index], -1)
            generated_image_bgr[part] = (
                generated_image_bgr[part] * (1 - part_alpha)
                + texture_image[part_id - 1, y_index, x_index] * part_alpha
            )
        return generated_image_bgr.astype(np.uint8)
