import math
from typing import List, Tuple
import torch

from detectron2.layers.rotated_boxes import pairwise_iou_rotated

from .boxes import Boxes


class RotatedBoxes(Boxes):
    """
    N rotated boxes as a float Nx5 tensor in `tensor`, each row (x_center, y_center, width,
    height, angle). The angle, in degrees (recommended range [-180, 180)), rotates the
    horizontal box of that center and size around its center, counter-clockwise if positive,
    in image space (x right, y down): (5, 3, 4, 2, 90) has the corners (4, 5), (4, 1), (6, 1),
    (6, 5) where (5, 3, 4, 2, 0) has (3, 2), (7, 2), (7, 4), (3, 4).
    """

    def __init__(self, tensor: torch.Tensor):
        device = tensor.device if isinstance(tensor, torch.Tensor) else torch.device("cpu")
        tensor = torch.as_tensor(tensor, dtype=torch.float32, device=device)
        if tensor.numel() == 0:
            # reshape keeps the result dependent on the input, which jit tracing needs.
            tensor = tensor.reshape((0, 5)).to(dtype=torch.float32, device=device)
        assert tensor.dim() == 2 and tensor.size(-1) == 5, tensor.size()

        self.tensor = tensor

    def clone(self) -> "RotatedBoxes":
        return RotatedBoxes(self.tensor.clone())

    def to(self, device: torch.device, non_blocking: bool = False):
        return RotatedBoxes(self.tensor.to(device=device, non_blocking=non_blocking))

    def area(self) -> torch.Tensor:
        return self.tensor[:, 2] * self.tensor[:, 3]

    def normalize_angles(self) -> None:
        """Restricts the angles to [-180, 180). Not in place, for torchscript: `tensor` is replaced."""
        angle_tensor = (self.tensor[:, 4] + 180.0) % 360.0 - 180.0
        self.tensor = torch.cat((self.tensor[:, :4], angle_tensor[:, None]), dim=1)

    def clip(self, box_size: Tuple[int, int], clip_angle_threshold: float = 1.0) -> None:
        """
        Like Boxes.clip, but only for boxes that are almost horizontal: those with
        abs(normalized angle) <= clip_angle_threshold (degrees). There is no single good way to
        clip the others; ops like ROIAlignRotated handle boxes that reach outside the image.
        """
        h, w = box_size

        self.normalize_angles()

        idx = torch.where(torch.abs(self.tensor[:, 4]) <= clip_angle_threshold)[0]
        center, size = self.tensor[idx, :2], self.tensor[idx, 2:4]
        x1, y1 = (center - size / 2.0).unbind(dim=1)
        x2, y2 = (center + size / 2.0).unbind(dim=1)

        x1 = x1.clamp(min=0, max=w)
        y1 = y1.clamp(min=0, max=h)
        x2 = x2.clamp(min=0, max=w)
        y2 = y2.clamp(min=0, max=h)

        self.tensor[idx, 0] = (x1 + x2) / 2.0
        self.tensor[idx, 1] = (y1 + y2) / 2.0
        # min(): numerical errors must not enlarge the box.
        self.tensor[idx, 2] = torch.min(size[:, 0], x2 - x1)
        self.tensor[idx, 3] = torch.min(size[:, 1], y2 - y1)

    def nonempty(self, threshold: float = 0.0) -> torch.Tensor:
        return (self.tensor[:, 2] > threshold) & (self.tensor[:, 3] > threshold)

    def __getitem__(self, item) -> "RotatedBoxes":
        if isinstance(item, int):
            return RotatedBoxes(self.tensor[item].view(1, -1))
        b = self.tensor[item]
        assert b.dim() == 2, "Indexing on RotatedBoxes with {} failed to return a matrix!".format(
            item
        )
        return RotatedBoxes(b)

    def __len__(self) -> int:
        return self.tensor.shape[0]

    def __repr__(self) -> str:
        return "RotatedBoxes(" + str(self.tensor) + ")"

    def inside_box(self, box_size: Tuple[int, int], boundary_threshold: int = 0) -> torch.Tensor:
        """Like Boxes.inside_box, for the horizontal bounding rectangle of each box."""
        height, width = box_size

        cnt_x = self.tensor[..., 0]
        cnt_y = self.tensor[..., 1]
        half_w = self.tensor[..., 2] / 2.0
        half_h = self.tensor[..., 3] / 2.0
        a = self.tensor[..., 4]
        c = torch.abs(torch.cos(a * math.pi / 180.0))
        s = torch.abs(torch.sin(a * math.pi / 180.0))
        max_rect_dx = c * half_w + s * half_h
        max_rect_dy = c * half_h + s * half_w

        return (
            (cnt_x - max_rect_dx >= -boundary_threshold)
            & (cnt_y - max_rect_dy >= -boundary_threshold)
            & (cnt_x + max_rect_dx < width + boundary_threshold)
            & (cnt_y + max_rect_dy < height + boundary_threshold)
        )

    def get_centers(self) -> torch.Tensor:
        return self.tensor[:, :2]

    def scale(self, scale_x: float, scale_y: float) -> None:
        """
        Scales in place. With scale_x != scale_y, a box whose angle is not a multiple of 90
        degrees becomes a parallelogram, which is approximated by a rotated rectangle.
        """
        self.tensor[:, 0] *= scale_x
        self.tensor[:, 1] *= scale_y
        theta = self.tensor[:, 4] * math.pi / 180.0
        c = torch.cos(theta)
        s = torch.sin(theta)

        # In the box's own frame, the midpoints of its left and top edges are (-w/2, 0) and
        # (0, -h/2); in the image they are (-c*w/2, s*w/2) and (-s*h/2, -c*h/2). Scaling
        # these two vectors by (scale_x, scale_y) gives the new half width and half height,
        # and the direction of the second one gives the new angle.
        self.tensor[:, 2] *= torch.sqrt((scale_x * c) ** 2 + (scale_y * s) ** 2)
        self.tensor[:, 3] *= torch.sqrt((scale_x * s) ** 2 + (scale_y * c) ** 2)
        self.tensor[:, 4] = torch.atan2(scale_x * s, scale_y * c) * 180 / math.pi

    @classmethod
    def cat(cls, boxes_list: List["RotatedBoxes"]) -> "RotatedBoxes":
        assert isinstance(boxes_list, (list, tuple))
        if len(boxes_list) == 0:
            return cls(torch.empty(0))
        assert all([isinstance(box, RotatedBoxes) for box in boxes_list])

        # torch.cat (not layers.cat): the result never shares storage with the inputs.
        return cls(torch.cat([b.tensor for b in boxes_list], dim=0))

    @property
    def device(self) -> torch.device:
        return self.tensor.device

    @torch.jit.unused
    def __iter__(self):
        yield from self.tensor


def pairwise_iou(boxes1: RotatedBoxes, boxes2: RotatedBoxes) -> None:
    """IoU [N, M] of all pairs of N and M rotated boxes."""
    return pairwise_iou_rotated(boxes1.tensor, boxes2.tensor)
