import math
import numpy as np
from enum import IntEnum, unique
from typing import List, Tuple, Union
import torch
from torch import device

_RawBoxType = Union[List[float], Tuple[float, ...], torch.Tensor, np.ndarray]


@unique
class BoxMode(IntEnum):
    """Ways to represent a box. The REL modes (relative to the image size) are not supported yet."""

    # (x0, y0, x1, y1) in absolute floating point coordinates, within [0, width or height].
    XYXY_ABS = 0
    # (x0, y0, w, h) in absolute floating point coordinates.
    XYWH_ABS = 1
    # (x0, y0, x1, y1) in [0, 1].
    XYXY_REL = 2
    # (x0, y0, w, h) in [0, 1].
    XYWH_REL = 3
    # (xc, yc, w, h, a): the center, the size and the angle in degrees ccw; absolute.
    XYWHA_ABS = 4

    @staticmethod
    def convert(box: _RawBoxType, from_mode: "BoxMode", to_mode: "BoxMode") -> _RawBoxType:
        """
        box: a k-tuple, a k-list or an Nxk array/tensor, where k = 4 or 5. Returns the converted
        box in the same type; the input is not modified.
        """
        if from_mode == to_mode:
            return box

        original_type = type(box)
        is_numpy = isinstance(box, np.ndarray)
        single_box = isinstance(box, (list, tuple))
        if single_box:
            assert len(box) == 4 or len(box) == 5, (
                "BoxMode.convert takes either a k-tuple/list or an Nxk array/tensor,"
                " where k == 4 or 5"
            )
            arr = torch.tensor(box)[None, :]
        elif is_numpy:
            arr = torch.from_numpy(np.asarray(box)).clone()
        else:
            arr = box.clone()

        relative = [BoxMode.XYXY_REL, BoxMode.XYWH_REL]
        assert (
            to_mode not in relative and from_mode not in relative
        ), "Relative mode not yet supported!"

        modes = (from_mode, to_mode)
        original_dtype = arr.dtype
        if modes == (BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS):
            assert (
                arr.shape[-1] == 5
            ), "The last dimension of input shape must be 5 for XYWHA format"
            xc, yc, w, h, a = arr.double().unbind(dim=1)
            c = torch.abs(torch.cos(a * math.pi / 180.0))
            s = torch.abs(torch.sin(a * math.pi / 180.0))
            # The horizontal bounding rectangle of the rotated box.
            new_w = c * w + s * h
            new_h = c * h + s * w
            x0 = xc - new_w / 2.0
            y0 = yc - new_h / 2.0
            arr = torch.stack((x0, y0, x0 + new_w, y0 + new_h), dim=1).to(dtype=original_dtype)
        elif modes == (BoxMode.XYWH_ABS, BoxMode.XYWHA_ABS):
            arr = arr.double()
            arr[:, :2] += arr[:, 2:4] / 2.0
            angles = torch.zeros((arr.shape[0], 1), dtype=arr.dtype)
            arr = torch.cat((arr, angles), axis=1).to(dtype=original_dtype)
        elif modes == (BoxMode.XYWH_ABS, BoxMode.XYXY_ABS):
            arr[:, 2:4] += arr[:, :2]
        elif modes == (BoxMode.XYXY_ABS, BoxMode.XYWH_ABS):
            arr[:, 2:4] -= arr[:, :2]
        else:
            raise NotImplementedError(
                "Conversion from BoxMode {} to {} is not supported yet".format(from_mode, to_mode)
            )

        if single_box:
            return original_type(arr.flatten().tolist())
        if is_numpy:
            return arr.numpy()
        return arr


class Boxes:
    """
    N boxes as a float Nx4 tensor in `tensor`, each row (x1, y1, x2, y2). Supports indexing,
    `to(device)`, `.device` and iteration, like a tensor.
    """

    def __init__(self, tensor: torch.Tensor):
        if not isinstance(tensor, torch.Tensor):
            tensor = torch.as_tensor(tensor, dtype=torch.float32, device=torch.device("cpu"))
        else:
            tensor = tensor.to(torch.float32)
        if tensor.numel() == 0:
            # reshape keeps the result dependent on the input, which jit tracing needs.
            tensor = tensor.reshape((-1, 4)).to(dtype=torch.float32)
        assert tensor.dim() == 2 and tensor.size(-1) == 4, tensor.size()

        self.tensor = tensor

    def clone(self) -> "Boxes":
        return Boxes(self.tensor.clone())

    def to(self, device: torch.device):
        # Boxes are always float32, so there is no to(dtype).
        return Boxes(self.tensor.to(device=device))

    def area(self) -> torch.Tensor:
        box = self.tensor
        return (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])

    def clip(self, box_size: Tuple[int, int]) -> None:
        """Clips in place to [0, width] x [0, height], for box_size (height, width)."""
        assert torch.isfinite(self.tensor).all(), "Box tensor contains infinite or NaN!"
        h, w = box_size
        x1 = self.tensor[:, 0].clamp(min=0, max=w)
        y1 = self.tensor[:, 1].clamp(min=0, max=h)
        x2 = self.tensor[:, 2].clamp(min=0, max=w)
        y2 = self.tensor[:, 3].clamp(min=0, max=h)
        self.tensor = torch.stack((x1, y1, x2, y2), dim=-1)

    def nonempty(self, threshold: float = 0.0) -> torch.Tensor:
        """Whether both sides of each box are larger than threshold."""
        box = self.tensor
        return ((box[:, 2] - box[:, 0]) > threshold) & ((box[:, 3] - box[:, 1]) > threshold)

    def __getitem__(self, item) -> "Boxes":
        """Indexes with an int (keeps one box), a slice or a bool vector. May share storage."""
        if isinstance(item, int):
            return Boxes(self.tensor[item].view(1, -1))
        b = self.tensor[item]
        assert b.dim() == 2, "Indexing on Boxes with {} failed to return a matrix!".format(item)
        return Boxes(b)

    def __len__(self) -> int:
        return self.tensor.shape[0]

    def __repr__(self) -> str:
        return "Boxes(" + str(self.tensor) + ")"

    def inside_box(self, box_size: Tuple[int, int], boundary_threshold: int = 0) -> torch.Tensor:
        """
        Whether each box is inside the box of box_size (height, width), extended by
        `boundary_threshold` on every side.
        """
        height, width = box_size
        return (
            (self.tensor[..., 0] >= -boundary_threshold)
            & (self.tensor[..., 1] >= -boundary_threshold)
            & (self.tensor[..., 2] < width + boundary_threshold)
            & (self.tensor[..., 3] < height + boundary_threshold)
        )

    def get_centers(self) -> torch.Tensor:
        return (self.tensor[:, :2] + self.tensor[:, 2:]) / 2

    def scale(self, scale_x: float, scale_y: float) -> None:
        self.tensor[:, 0::2] *= scale_x
        self.tensor[:, 1::2] *= scale_y

    @classmethod
    def cat(cls, boxes_list: List["Boxes"]) -> "Boxes":
        assert isinstance(boxes_list, (list, tuple))
        if len(boxes_list) == 0:
            return cls(torch.empty(0))
        assert all([isinstance(box, Boxes) for box in boxes_list])

        # torch.cat (not layers.cat): the result never shares storage with the inputs.
        return cls(torch.cat([b.tensor for b in boxes_list], dim=0))

    @property
    def device(self) -> device:
        return self.tensor.device

    # torchscript supports neither yield nor iter().
    @torch.jit.unused
    def __iter__(self):
        yield from self.tensor


def pairwise_intersection(boxes1: Boxes, boxes2: Boxes) -> torch.Tensor:
    """Intersection areas [N, M] of all pairs of N and M XYXY boxes."""
    boxes1, boxes2 = boxes1.tensor, boxes2.tensor
    width_height = torch.min(boxes1[:, None, 2:], boxes2[:, 2:]) - torch.max(
        boxes1[:, None, :2], boxes2[:, :2]
    )  # [N,M,2]

    width_height.clamp_(min=0)
    return width_height.prod(dim=2)


def pairwise_iou(boxes1: Boxes, boxes2: Boxes) -> torch.Tensor:
    """IoU [N, M] of all pairs of N and M XYXY boxes; 0 where they do not intersect."""
    area1 = boxes1.area()
    area2 = boxes2.area()
    inter = pairwise_intersection(boxes1, boxes2)

    return torch.where(
        inter > 0,
        inter / (area1[:, None] + area2 - inter),
        torch.zeros(1, dtype=inter.dtype, device=inter.device),
    )


def pairwise_ioa(boxes1: Boxes, boxes2: Boxes) -> torch.Tensor:
    """Like pairwise_iou, but the intersection over the area of boxes2: [N, M]."""
    area2 = boxes2.area()
    inter = pairwise_intersection(boxes1, boxes2)

    return torch.where(
        inter > 0, inter / area2, torch.zeros(1, dtype=inter.dtype, device=inter.device)
    )


def pairwise_point_box_distance(points: torch.Tensor, boxes: Boxes):
    """
    Distances (N, M, 4) from N points (x, y) to the left, top, right and bottom edges of M
    boxes; all positive when the point is inside the box.
    """
    x, y = points.unsqueeze(dim=2).unbind(dim=1)  # (N, 1)
    x0, y0, x1, y1 = boxes.tensor.unsqueeze(dim=0).unbind(dim=2)  # (1, M)
    return torch.stack([x - x0, y - y0, x1 - x, y1 - y], dim=2)


def matched_pairwise_iou(boxes1: Boxes, boxes2: Boxes) -> torch.Tensor:
    """IoU [N] of boxes1[i] with boxes2[i], for two Boxes of the same length."""
    assert len(boxes1) == len(
        boxes2
    ), "boxlists should have the same" "number of entries, got {}, {}".format(
        len(boxes1), len(boxes2)
    )
    box1, box2 = boxes1.tensor, boxes2.tensor
    wh = (torch.min(box1[:, 2:], box2[:, 2:]) - torch.max(box1[:, :2], box2[:, :2])).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    return inter / (boxes1.area() + boxes2.area() - inter)
