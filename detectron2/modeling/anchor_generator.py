# Copyright (c) Facebook, Inc. and its affiliates.
import collections
import math
from typing import List
import torch
from torch import nn

from detectron2.config.config import configurable
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.layers.wrappers import move_device_like
from detectron2.structures.boxes import Boxes
from detectron2.structures.rotated_boxes import RotatedBoxes
from detectron2.utils.registry import Registry

ANCHOR_GENERATOR_REGISTRY = Registry("ANCHOR_GENERATOR")
ANCHOR_GENERATOR_REGISTRY.__doc__ = """
Registry of anchor generators: a registered object is called as `obj(cfg, input_shape)` and
gives the module that makes the anchors for the feature maps.
"""


class BufferList(nn.Module):
    """Tensors held as non-persistent buffers "0", "1", ..., so they follow the module's device."""

    def __init__(self, buffers):
        super().__init__()
        for i, buffer in enumerate(buffers):
            self.register_buffer(str(i), buffer, persistent=False)

    def __len__(self):
        return len(self._buffers)

    def __iter__(self):
        return iter(self._buffers.values())


def _create_grid_offsets(
    size: List[int], stride: int, offset: float, target_device_tensor: torch.Tensor
):
    """The flattened x and y positions of the cells of a (height, width) grid, row by row."""
    grid_height, grid_width = size
    shifts_x = move_device_like(
        torch.arange(offset * stride, grid_width * stride, step=stride, dtype=torch.float32),
        target_device_tensor,
    )
    shifts_y = move_device_like(
        torch.arange(offset * stride, grid_height * stride, step=stride, dtype=torch.float32),
        target_device_tensor,
    )
    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x)
    return shift_x.reshape(-1), shift_y.reshape(-1)


def _broadcast_params(params, num_features, name):
    assert isinstance(
        params, collections.abc.Sequence
    ), f"{name} in anchor generator has to be a list! Got {params}."
    assert len(params), f"{name} in anchor generator cannot be empty!"
    if not isinstance(params[0], collections.abc.Sequence):
        return [params] * num_features
    if len(params) == 1:
        return list(params) * num_features
    assert len(params) == num_features, (
        f"Got {name} of length {len(params)} in anchor generator, "
        f"but the number of input features is {num_features}!"
    )
    return params


def _init_generator(generator, strides, offset, **params):
    """params are the arguments of generate_cell_anchors, each given per feature map,
    for all of them at once, or as a single nested list for all."""
    generator.strides = strides
    generator.num_features = len(strides)
    per_feature = [_broadcast_params(v, generator.num_features, k) for k, v in params.items()]
    generator.cell_anchors = BufferList(
        [generator.generate_cell_anchors(*args).float() for args in zip(*per_feature)]
    )
    generator.offset = offset
    assert 0.0 <= generator.offset < 1.0, generator.offset


@ANCHOR_GENERATOR_REGISTRY.register()
class DefaultAnchorGenerator(nn.Module):
    box_dim: torch.jit.Final[int] = 4

    @configurable
    def __init__(self, *, sizes, aspect_ratios, strides, offset=0.5):
        """sizes are square roots of anchor areas in input pixels, aspect_ratios are
        height / width, strides those of the feature maps, and offset the position of the
        first anchor center within a cell, as a fraction of the stride in [0, 1)."""
        super().__init__()
        _init_generator(self, strides, offset, sizes=sizes, aspect_ratios=aspect_ratios)

    @classmethod
    def from_config(cls, cfg, input_shape: List[ShapeSpec]):
        return {
            "sizes": cfg.MODEL.ANCHOR_GENERATOR.SIZES,
            "aspect_ratios": cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS,
            "strides": [x.stride for x in input_shape],
            "offset": cfg.MODEL.ANCHOR_GENERATOR.OFFSET,
        }

    @property
    @torch.jit.unused
    def num_cell_anchors(self):
        return self.num_anchors

    @property
    @torch.jit.unused
    def num_anchors(self):
        """Anchors per pixel of each feature map."""
        return [len(cell_anchors) for cell_anchors in self.cell_anchors]

    def _grid_anchors(self, grid_sizes: List[List[int]]):
        anchors = []
        # Iterating named_buffers() is what TorchScript can compile.
        buffers: List[torch.Tensor] = [x[1] for x in self.cell_anchors.named_buffers()]
        for size, stride, base_anchors in zip(grid_sizes, self.strides, buffers):
            shift_x, shift_y = _create_grid_offsets(size, stride, self.offset, base_anchors)
            shifts = torch.stack((shift_x, shift_y, shift_x, shift_y), dim=1)
            anchors.append((shifts.view(-1, 1, 4) + base_anchors.view(1, -1, 4)).reshape(-1, 4))
        return anchors

    def generate_cell_anchors(self, sizes=(32, 64, 128, 256, 512), aspect_ratios=(0.5, 1, 2)):
        """XYXY anchors centered at (0, 0), ordered by size first, then by aspect ratio."""
        anchors = []
        for size in sizes:
            area = size**2.0
            for aspect_ratio in aspect_ratios:
                w = math.sqrt(area / aspect_ratio)
                h = aspect_ratio * w
                anchors.append([-w / 2.0, -h / 2.0, w / 2.0, h / 2.0])
        return torch.tensor(anchors)

    def forward(self, features: List[torch.Tensor]):
        grid_sizes = [feature_map.shape[-2:] for feature_map in features]
        return [Boxes(x) for x in self._grid_anchors(grid_sizes)]


@ANCHOR_GENERATOR_REGISTRY.register()
class RotatedAnchorGenerator(nn.Module):
    box_dim: int = 5

    @configurable
    def __init__(self, *, sizes, aspect_ratios, strides, angles, offset=0.5):
        """As DefaultAnchorGenerator, with angles in degrees, counter-clockwise."""
        super().__init__()
        _init_generator(
            self, strides, offset, sizes=sizes, aspect_ratios=aspect_ratios, angles=angles
        )

    @classmethod
    def from_config(cls, cfg, input_shape: List[ShapeSpec]):
        return dict(
            DefaultAnchorGenerator.from_config(cfg, input_shape),
            angles=cfg.MODEL.ANCHOR_GENERATOR.ANGLES,
        )

    @property
    def num_cell_anchors(self):
        return self.num_anchors

    @property
    def num_anchors(self):
        return [len(cell_anchors) for cell_anchors in self.cell_anchors]

    def _grid_anchors(self, grid_sizes: List[List[int]]):
        anchors = []
        for size, stride, base_anchors in zip(grid_sizes, self.strides, self.cell_anchors):
            shift_x, shift_y = _create_grid_offsets(size, stride, self.offset, base_anchors)
            zeros = torch.zeros_like(shift_x)
            shifts = torch.stack((shift_x, shift_y, zeros, zeros, zeros), dim=1)
            anchors.append((shifts.view(-1, 1, 5) + base_anchors.view(1, -1, 5)).reshape(-1, 5))
        return anchors

    def generate_cell_anchors(
        self,
        sizes=(32, 64, 128, 256, 512),
        aspect_ratios=(0.5, 1, 2),
        angles=(-90, -60, -30, 0, 30, 60, 90),
    ):
        """(x_ctr, y_ctr, w, h, angle) anchors centered at (0, 0); angles vary fastest."""
        anchors = []
        for size in sizes:
            area = size**2.0
            for aspect_ratio in aspect_ratios:
                w = math.sqrt(area / aspect_ratio)
                h = aspect_ratio * w
                anchors.extend([0, 0, w, h, a] for a in angles)
        return torch.tensor(anchors)

    def forward(self, features):
        grid_sizes = [feature_map.shape[-2:] for feature_map in features]
        return [RotatedBoxes(x) for x in self._grid_anchors(grid_sizes)]


def build_anchor_generator(cfg, input_shape):
    return ANCHOR_GENERATOR_REGISTRY.get(cfg.MODEL.ANCHOR_GENERATOR.NAME)(cfg, input_shape)
