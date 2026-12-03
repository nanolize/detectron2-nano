import math
from typing import List, Optional
import torch
from torch import nn
from torchvision.ops import RoIPool

from detectron2.layers import ROIAlign, ROIAlignRotated, cat, nonzero_tuple, shapes_to_tensor
from detectron2.structures import Boxes
from detectron2.utils.tracing import assert_fx_safe, is_fx_tracing

# For torchscript, which has no Union, the list[Boxes] | list[RotatedBoxes] arguments of
# this file are annotated as List[Boxes] only.

__all__ = ["ROIPooler"]


def assign_boxes_to_levels(
    box_lists: List[Boxes],
    min_level: int,
    max_level: int,
    canonical_box_size: int,
    canonical_level: int,
):
    """
    Assigns each box of `box_lists` (the Boxes or RotatedBoxes of each image) to a feature
    level by Eqn.(1) of the FPN paper, clamped to [min_level, max_level]. Returns an int64
    vector over the concatenated boxes: the level of each as an offset from `min_level`.
    """
    box_sizes = torch.sqrt(cat([boxes.area() for boxes in box_lists]))
    level_assignments = torch.floor(
        canonical_level + torch.log2(box_sizes / canonical_box_size + 1e-8)
    )
    level_assignments = torch.clamp(level_assignments, min=min_level, max=max_level)
    return level_assignments.to(torch.int64) - min_level


# Scripted in tracing, so that no device is hard-coded.
@torch.jit.script_if_tracing
def _convert_boxes_to_pooler_format(boxes: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    sizes = sizes.to(device=boxes.device)
    indices = torch.repeat_interleave(
        torch.arange(len(sizes), dtype=boxes.dtype, device=boxes.device), sizes
    )
    return cat([indices[:, None], boxes], dim=1)


def convert_boxes_to_pooler_format(box_lists: List[Boxes]):
    """
    Concatenates the Boxes (or RotatedBoxes) of the images of a batch into the (M, 5) format
    of the pooling ops, (batch index, x0, y0, x1, y1), or (M, 6) for rotated boxes.
    """
    boxes = torch.cat([x.tensor for x in box_lists], dim=0)
    # __len__() returns a tensor in tracing.
    sizes = shapes_to_tensor([x.__len__() for x in box_lists])
    return _convert_boxes_to_pooler_format(boxes, sizes)


@torch.jit.script_if_tracing
def _create_zeros(
    batch_target: Optional[torch.Tensor],
    channels: int,
    height: int,
    width: int,
    like_tensor: torch.Tensor,
) -> torch.Tensor:
    batches = batch_target.shape[0] if batch_target is not None else 0
    sizes = (batches, channels, height, width)
    return torch.zeros(sizes, dtype=like_tensor.dtype, device=like_tensor.device)


class ROIPooler(nn.Module):

    def __init__(
        self,
        output_size,
        scales,
        sampling_ratio,
        pooler_type,
        canonical_box_size=224,
        canonical_level=4,
    ):
        """
        Args:
            output_size (int, tuple[int] or list[int]): size of the pooled region.
            scales (list[float]): 1/stride of each feature map. Strides are powers of 2, and
                several scales have to halve from one to the next.
            sampling_ratio (int): the `sampling_ratio` of the ROIAlign ops.
            pooler_type (string): "ROIAlign", "ROIAlignV2", "ROIPool" or "ROIAlignRotated".
            canonical_box_size (int): the box size in pixels (sqrt of the area) that is pooled
                from the level `canonical_level`; the defaults follow the FPN paper. A box of
                4x that area uses the next level, and so on, within the levels that exist.
        """
        super().__init__()

        if isinstance(output_size, int):
            output_size = (output_size, output_size)
        assert len(output_size) == 2
        assert isinstance(output_size[0], int) and isinstance(output_size[1], int)
        self.output_size = output_size

        if pooler_type in ("ROIAlign", "ROIAlignV2"):
            aligned = pooler_type == "ROIAlignV2"

            def level_pooler(scale):
                return ROIAlign(
                    output_size, spatial_scale=scale, sampling_ratio=sampling_ratio, aligned=aligned
                )

        elif pooler_type == "ROIPool":

            def level_pooler(scale):
                return RoIPool(output_size, spatial_scale=scale)

        elif pooler_type == "ROIAlignRotated":

            def level_pooler(scale):
                return ROIAlignRotated(
                    output_size, spatial_scale=scale, sampling_ratio=sampling_ratio
                )

        else:
            raise ValueError("Unknown pooler type: {}".format(pooler_type))
        self.level_poolers = nn.ModuleList(level_pooler(scale) for scale in scales)

        # The level of a scale 1/stride is log2(stride).
        min_level = -(math.log2(scales[0]))
        max_level = -(math.log2(scales[-1]))
        assert math.isclose(min_level, int(min_level)) and math.isclose(
            max_level, int(max_level)
        ), "Featuremap stride is not power of 2!"
        self.min_level = int(min_level)
        self.max_level = int(max_level)
        assert (
            len(scales) == self.max_level - self.min_level + 1
        ), "[ROIPooler] Sizes of input featuremaps do not form a pyramid!"
        assert 0 <= self.min_level and self.min_level <= self.max_level
        self.canonical_level = canonical_level
        assert canonical_box_size > 0
        self.canonical_box_size = canonical_box_size

    def forward(self, x: List[torch.Tensor], box_lists: List[Boxes]):
        """
        Args:
            x (list[Tensor]): NCHW feature maps, with the scales given to the constructor.
            box_lists (list[Boxes] | list[RotatedBoxes]): the boxes of each image, in image
                coordinates.

        Returns:
            Tensor: (M, C, output_size, output_size) features of all M boxes, in their order.
        """
        num_level_assignments = len(self.level_poolers)

        if not is_fx_tracing():
            torch._assert(
                isinstance(x, list) and isinstance(box_lists, list),
                "Arguments to pooler must be lists",
            )
        assert_fx_safe(
            len(x) == num_level_assignments,
            "unequal value, num_level_assignments={}, but x is list of {} Tensors".format(
                num_level_assignments, len(x)
            ),
        )
        assert_fx_safe(
            len(box_lists) == x[0].size(0),
            "unequal value, x[0] batch dim 0 is {}, but box_list has length {}".format(
                x[0].size(0), len(box_lists)
            ),
        )
        if len(box_lists) == 0:
            return _create_zeros(None, x[0].shape[1], *self.output_size, x[0])

        pooler_fmt_boxes = convert_boxes_to_pooler_format(box_lists)

        if num_level_assignments == 1:
            return self.level_poolers[0](x[0], pooler_fmt_boxes)

        level_assignments = assign_boxes_to_levels(
            box_lists, self.min_level, self.max_level, self.canonical_box_size, self.canonical_level
        )

        num_channels = x[0].shape[1]
        output_size = self.output_size[0]

        output = _create_zeros(pooler_fmt_boxes, num_channels, output_size, output_size, x[0])

        for level, pooler in enumerate(self.level_poolers):
            inds = nonzero_tuple(level_assignments == level)[0]
            pooler_fmt_boxes_level = pooler_fmt_boxes[inds]
            # index_put_ and not advanced indexing: see pytorch issue 49852.
            output.index_put_((inds,), pooler(x[level], pooler_fmt_boxes_level))

        return output
