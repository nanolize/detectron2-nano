# Copyright (c) Facebook, Inc. and its affiliates.
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import torch
from torch.nn import functional as F

from detectron2.structures.boxes import BoxMode
from detectron2.structures.instances import Instances
from detectron2.utils.registry import Registry

DENSEPOSE_LOSS_REGISTRY = Registry("DENSEPOSE_LOSS")

LossDict = Dict[str, torch.Tensor]


def _linear_interpolation_utilities(v_norm, v0_src, size_src, v0_dst, size_dst, size_z):
    """
    For points at v0_src + v_norm * size_src / 256 and `size_z` cells that span
    (v0_dst, v0_dst + size_dst), returns the lower and upper cell of each
    point, the weight of the upper one and whether the point lies in the span.
    """
    v = v0_src + v_norm * size_src / 256.0
    j_valid = (v - v0_dst >= 0) * (v - v0_dst < size_dst)
    v_grid = (v - v0_dst) * size_z / size_dst
    v_lo = v_grid.floor().long().clamp(min=0, max=size_z - 1)
    v_hi = (v_lo + 1).clamp(max=size_z - 1)
    v_w = torch.min(v_hi.float(), v_grid) - v_lo.float()
    return v_lo, v_hi, v_w, j_valid


@dataclass
class BilinearInterpolationHelper:
    """
    Samples estimates [N, C, H, W] at the M annotated points. All tensors have
    size M: j_valid tells the points inside the estimated box, y_lo, y_hi,
    x_lo, x_hi the four neighbours of a point and w_* their weights.
    """

    packed_annotations: Any
    j_valid: torch.Tensor
    y_lo: torch.Tensor
    y_hi: torch.Tensor
    x_lo: torch.Tensor
    x_hi: torch.Tensor
    w_ylo_xlo: torch.Tensor
    w_ylo_xhi: torch.Tensor
    w_yhi_xlo: torch.Tensor
    w_yhi_xhi: torch.Tensor

    @staticmethod
    def from_matches(
        packed_annotations: Any, densepose_outputs_size_hw: Tuple[int, int]
    ) -> "BilinearInterpolationHelper":
        zh, zw = densepose_outputs_size_hw
        box_indices = packed_annotations.point_bbox_with_dp_indices
        x0_gt, y0_gt, w_gt, h_gt = packed_annotations.bbox_xywh_gt[box_indices].unbind(dim=1)
        x0_est, y0_est, w_est, h_est = packed_annotations.bbox_xywh_est[box_indices].unbind(dim=1)
        x_lo, x_hi, x_w, jx_valid = _linear_interpolation_utilities(
            packed_annotations.x_gt, x0_gt, w_gt, x0_est, w_est, zw
        )
        y_lo, y_hi, y_w, jy_valid = _linear_interpolation_utilities(
            packed_annotations.y_gt, y0_gt, h_gt, y0_est, h_est, zh
        )
        return BilinearInterpolationHelper(
            packed_annotations,
            jx_valid * jy_valid,
            y_lo,
            y_hi,
            x_lo,
            x_hi,
            (1.0 - x_w) * (1.0 - y_w),
            x_w * (1.0 - y_w),
            (1.0 - x_w) * y_w,
            x_w * y_w,
        )

    def extract_at_points(
        self,
        z_est,
        slice_fine_segm=None,
        w_ylo_xlo=None,
        w_ylo_xhi=None,
        w_yhi_xlo=None,
        w_yhi_xhi=None,
    ):
        """
        By default each point takes the channel of its gt fine segmentation
        label; with a slice, the weights have to broadcast against [M, C].
        """
        if slice_fine_segm is None:
            slice_fine_segm = self.packed_annotations.fine_segm_labels_gt
        w_ylo_xlo = self.w_ylo_xlo if w_ylo_xlo is None else w_ylo_xlo
        w_ylo_xhi = self.w_ylo_xhi if w_ylo_xhi is None else w_ylo_xhi
        w_yhi_xlo = self.w_yhi_xlo if w_yhi_xlo is None else w_yhi_xlo
        w_yhi_xhi = self.w_yhi_xhi if w_yhi_xhi is None else w_yhi_xhi

        index_bbox = self.packed_annotations.point_bbox_indices
        return (
            z_est[index_bbox, slice_fine_segm, self.y_lo, self.x_lo] * w_ylo_xlo
            + z_est[index_bbox, slice_fine_segm, self.y_lo, self.x_hi] * w_ylo_xhi
            + z_est[index_bbox, slice_fine_segm, self.y_hi, self.x_lo] * w_yhi_xlo
            + z_est[index_bbox, slice_fine_segm, self.y_hi, self.x_hi] * w_yhi_xhi
        )

    def extract_all_channels_at_points(self, z_est):
        """Returns [M, C]."""
        return self.extract_at_points(
            z_est,
            slice_fine_segm=slice(None),
            w_ylo_xlo=self.w_ylo_xlo[:, None],
            w_ylo_xhi=self.w_ylo_xhi[:, None],
            w_yhi_xlo=self.w_yhi_xlo[:, None],
            w_yhi_xhi=self.w_yhi_xhi[:, None],
        )


def resample_data(
    z, bbox_xywh_src, bbox_xywh_dst, wout, hout, mode: str = "nearest", padding_mode: str = "zeros"
):
    """
    Resamples z [N, C, H, W], which spans the boxes bbox_xywh_src [N, 4], over
    the boxes bbox_xywh_dst [N, 4]: [N, C, hout, wout].
    """
    n = bbox_xywh_src.size(0)
    assert n == bbox_xywh_dst.size(0), (
        "The number of "
        "source ROIs for resampling ({}) should be equal to the number "
        "of destination ROIs ({})".format(bbox_xywh_src.size(0), bbox_xywh_dst.size(0))
    )

    def axis_grid(start_src, size_src, start_dst, size_dst, size_out):
        # [n, size_out] positions along the destination box, in [-1, 1] over the source box
        start = 2 * (start_dst - start_src) / size_src - 1
        end = 2 * (start_dst + size_dst - start_src) / size_src - 1
        steps = torch.arange(size_out, device=z.device, dtype=torch.float) / size_out
        return steps[None, :] * (end - start)[:, None] + start[:, None]

    x0src, y0src, wsrc, hsrc = bbox_xywh_src.unbind(dim=1)
    x0dst, y0dst, wdst, hdst = bbox_xywh_dst.unbind(dim=1)
    grid_x = axis_grid(x0src, wsrc, x0dst, wdst, wout)[:, None, :].expand(n, hout, wout)
    grid_y = axis_grid(y0src, hsrc, y0dst, hdst, hout)[:, :, None].expand(n, hout, wout)
    grid = torch.stack((grid_x, grid_y), dim=3)
    return F.grid_sample(z, grid, mode=mode, padding_mode=padding_mode, align_corners=True)


class AnnotationsAccumulator(ABC):
    @abstractmethod
    def accumulate(self, instances_one_image: Instances):
        pass

    @abstractmethod
    def pack(self) -> Any:
        pass


def accumulate_matched_instances(accumulator, instances_one_image: Instances):
    """Calls `accumulator._do_accumulate` for the instances with DensePose annotations."""
    boxes_xywh_est = BoxMode.convert(
        instances_one_image.proposal_boxes.tensor.clone(), BoxMode.XYXY_ABS, BoxMode.XYWH_ABS
    )
    boxes_xywh_gt = BoxMode.convert(
        instances_one_image.gt_boxes.tensor.clone(), BoxMode.XYXY_ABS, BoxMode.XYWH_ABS
    )
    n_matches = len(boxes_xywh_gt)
    assert n_matches == len(
        boxes_xywh_est
    ), f"Got {len(boxes_xywh_est)} proposal boxes and {len(boxes_xywh_gt)} GT boxes"
    if not n_matches:
        return
    if (
        not hasattr(instances_one_image, "gt_densepose")
        or instances_one_image.gt_densepose is None
    ):
        accumulator.nxt_bbox_index += n_matches
        return
    for box_xywh_est, box_xywh_gt, dp_gt in zip(
        boxes_xywh_est, boxes_xywh_gt, instances_one_image.gt_densepose
    ):
        if (dp_gt is not None) and (len(dp_gt.x) > 0):
            accumulator._do_accumulate(box_xywh_gt, box_xywh_est, dp_gt)
        accumulator.nxt_bbox_index += 1


def accumulate_points_and_boxes(accumulator, box_xywh_gt, box_xywh_est, dp_gt, point_data):
    """point_data: any tensor with one element per annotated point"""
    accumulator.x_gt.append(dp_gt.x)
    accumulator.y_gt.append(dp_gt.y)
    if hasattr(dp_gt, "segm"):
        accumulator.s_gt.append(dp_gt.segm.unsqueeze(0))
    accumulator.bbox_xywh_gt.append(box_xywh_gt.view(-1, 4))
    accumulator.bbox_xywh_est.append(box_xywh_est.view(-1, 4))
    accumulator.point_bbox_with_dp_indices.append(
        torch.full_like(point_data, accumulator.nxt_bbox_with_dp_index)
    )
    accumulator.point_bbox_indices.append(torch.full_like(point_data, accumulator.nxt_bbox_index))
    accumulator.bbox_indices.append(accumulator.nxt_bbox_index)
    accumulator.nxt_bbox_with_dp_index += 1


def pack_points_and_boxes(accumulator) -> Dict[str, Any]:
    return {
        "x_gt": torch.cat(accumulator.x_gt, 0),
        "y_gt": torch.cat(accumulator.y_gt, 0),
        # segmentation is only used when all instances have it
        "coarse_segm_gt": (
            torch.cat(accumulator.s_gt, 0)
            if len(accumulator.s_gt) == len(accumulator.bbox_xywh_gt)
            else None
        ),
        "bbox_xywh_gt": torch.cat(accumulator.bbox_xywh_gt, 0),
        "bbox_xywh_est": torch.cat(accumulator.bbox_xywh_est, 0),
        "point_bbox_with_dp_indices": torch.cat(accumulator.point_bbox_with_dp_indices, 0),
        "point_bbox_indices": torch.cat(accumulator.point_bbox_indices, 0),
        "bbox_indices": torch.as_tensor(
            accumulator.bbox_indices, dtype=torch.long, device=accumulator.x_gt[0].device
        ),
    }


@dataclass
class PackedChartBasedAnnotations:
    """
    K points of N instances with DensePose annotations: point data is [K], box
    data [N, ...]. point_bbox_with_dp_indices index these N instances;
    point_bbox_indices and bbox_indices index all matched instances.
    """

    fine_segm_labels_gt: torch.Tensor
    x_gt: torch.Tensor
    y_gt: torch.Tensor
    u_gt: torch.Tensor
    v_gt: torch.Tensor
    coarse_segm_gt: Optional[torch.Tensor]
    bbox_xywh_gt: torch.Tensor
    bbox_xywh_est: torch.Tensor
    point_bbox_with_dp_indices: torch.Tensor
    point_bbox_indices: torch.Tensor
    bbox_indices: torch.Tensor


class ChartBasedAnnotationsAccumulator(AnnotationsAccumulator):
    def __init__(self):
        self.i_gt = []
        self.x_gt = []
        self.y_gt = []
        self.u_gt = []
        self.v_gt = []
        self.s_gt = []
        self.bbox_xywh_gt = []
        self.bbox_xywh_est = []
        self.point_bbox_with_dp_indices = []
        self.point_bbox_indices = []
        self.bbox_indices = []
        self.nxt_bbox_with_dp_index = 0
        self.nxt_bbox_index = 0

    def accumulate(self, instances_one_image: Instances):
        accumulate_matched_instances(self, instances_one_image)

    def _do_accumulate(self, box_xywh_gt: torch.Tensor, box_xywh_est: torch.Tensor, dp_gt):
        self.i_gt.append(dp_gt.i)
        self.u_gt.append(dp_gt.u)
        self.v_gt.append(dp_gt.v)
        accumulate_points_and_boxes(self, box_xywh_gt, box_xywh_est, dp_gt, dp_gt.i)

    def pack(self) -> Optional[PackedChartBasedAnnotations]:
        if not len(self.i_gt):
            return None
        packed = pack_points_and_boxes(self)
        for name in ("point_bbox_with_dp_indices", "point_bbox_indices"):
            packed[name] = packed[name].long()
        return PackedChartBasedAnnotations(
            fine_segm_labels_gt=torch.cat(self.i_gt, 0).long(),
            u_gt=torch.cat(self.u_gt, 0),
            v_gt=torch.cat(self.v_gt, 0),
            **packed,
        )


def extract_packed_annotations_from_matches(
    proposals_with_targets: List[Instances], accumulator: AnnotationsAccumulator
) -> Any:
    for proposals_targets_per_image in proposals_with_targets:
        accumulator.accumulate(proposals_targets_per_image)
    return accumulator.pack()


def sample_random_indices(
    n_indices: int, n_samples: int, device: Optional[torch.device] = None
) -> Optional[torch.Tensor]:
    """Returns None, for all indices, unless 0 < n_samples < n_indices."""
    if (n_samples <= 0) or (n_indices <= n_samples):
        return None
    return torch.randperm(n_indices, device=device)[:n_samples]
