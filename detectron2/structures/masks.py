import itertools
import numpy as np
from typing import Any, Iterator, List, Union
import pycocotools.mask as mask_util
import torch
from torch import device

from detectron2.layers.roi_align import ROIAlign
from detectron2.utils.memory import retry_if_cuda_oom

from .boxes import Boxes


def polygon_area(x, y):
    # The shoelace formula.
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def polygons_to_bitmask(polygons: List[np.ndarray], height: int, width: int) -> np.ndarray:
    """polygons: arrays [x0, y0, x1, y1, ...]. Returns a bool mask of shape (height, width)."""
    if len(polygons) == 0:
        # The COCO API cannot rasterize an empty list.
        return np.zeros((height, width)).astype(bool)
    rles = mask_util.frPyObjects(polygons, height, width)
    return mask_util.decode(mask_util.merge(rles)).astype(bool)


def rasterize_polygons_within_box(
    polygons: List[np.ndarray], box: np.ndarray, mask_size: int
) -> torch.Tensor:
    """
    Rasterizes the polygons of one instance, cropped to `box` (4 XYXY numbers), into a bool
    tensor (mask_size, mask_size).
    """
    w, h = box[2] - box[0], box[3] - box[1]
    # max(): a degenerate box must not give a huge scale.
    scale = [mask_size / max(w, 0.1), mask_size / max(h, 0.1)]
    polygons = [((p.reshape(-1, 2) - box[:2]) * scale).reshape(-1) for p in polygons]
    return torch.from_numpy(polygons_to_bitmask(polygons, mask_size, mask_size))


def _extent(occupied: torch.Tensor):
    """The first and one past the last True index of each row of a bool (N, L) tensor."""
    occupied = occupied.to(torch.uint8)
    first = occupied.argmax(dim=1)
    return first, occupied.shape[1] - occupied.flip(1).argmax(dim=1)


class BitMasks:
    """The masks of the N instances of one image as a bool tensor (N, H, W) in `tensor`."""

    def __init__(self, tensor: Union[torch.Tensor, np.ndarray]):
        if isinstance(tensor, torch.Tensor):
            tensor = tensor.to(torch.bool)
        else:
            tensor = torch.as_tensor(tensor, dtype=torch.bool, device=torch.device("cpu"))
        assert tensor.dim() == 3, tensor.size()
        self.image_size = tensor.shape[1:]
        self.tensor = tensor

    @torch.jit.unused
    def to(self, *args: Any, **kwargs: Any) -> "BitMasks":
        return BitMasks(self.tensor.to(*args, **kwargs))

    @property
    def device(self) -> torch.device:
        return self.tensor.device

    @torch.jit.unused
    def __getitem__(self, item: Union[int, slice, torch.BoolTensor]) -> "BitMasks":
        """Indexes the masks: an int (keeps one), a slice or a bool vector."""
        if isinstance(item, int):
            return BitMasks(self.tensor[item].unsqueeze(0))
        m = self.tensor[item]
        assert m.dim() == 3, "Indexing on BitMasks with {} returns a tensor with shape {}!".format(
            item, m.shape
        )
        return BitMasks(m)

    @torch.jit.unused
    def __iter__(self) -> torch.Tensor:
        yield from self.tensor

    @torch.jit.unused
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(num_instances={len(self.tensor)})"

    def __len__(self) -> int:
        return self.tensor.shape[0]

    def nonempty(self) -> torch.Tensor:
        return self.tensor.flatten(1).any(dim=1)

    @staticmethod
    def from_polygon_masks(
        polygon_masks: Union["PolygonMasks", List[List[np.ndarray]]],
        height: int,
        width: int,
    ) -> "BitMasks":
        if isinstance(polygon_masks, PolygonMasks):
            polygon_masks = polygon_masks.polygons
        masks = [polygons_to_bitmask(p, height, width) for p in polygon_masks]
        if len(masks):
            return BitMasks(torch.stack([torch.from_numpy(x) for x in masks]))
        return BitMasks(torch.empty(0, height, width, dtype=torch.bool))

    @staticmethod
    def from_roi_masks(roi_masks: "ROIMasks", height: int, width: int) -> "BitMasks":
        return roi_masks.to_bitmasks(height, width)

    def crop_and_resize(self, boxes: torch.Tensor, mask_size: int) -> torch.Tensor:
        """
        Crops each mask by its box (Nx4) and resizes it: bool (N, mask_size, mask_size), e.g.
        as Mask R-CNN training targets.
        """
        assert len(boxes) == len(self), "{} != {}".format(len(boxes), len(self))
        device = self.tensor.device

        batch_inds = torch.arange(len(boxes), device=device).to(dtype=boxes.dtype)[:, None]
        rois = torch.cat([batch_inds, boxes], dim=1).to(device=device)  # Nx5

        bit_masks = self.tensor.to(dtype=torch.float32)
        output = ROIAlign((mask_size, mask_size), 1.0, 0, aligned=True).forward(
            bit_masks[:, None, :, :], rois
        )
        return output.squeeze(1) >= 0.5

    def get_bounding_boxes(self) -> Boxes:
        """Tight boxes around the masks, on the CPU; all zeros for an empty mask."""
        boxes = torch.zeros(self.tensor.shape[0], 4, dtype=torch.float32)
        if self.tensor.numel() == 0:
            return Boxes(boxes)

        x0, x1 = _extent(torch.any(self.tensor, dim=1))
        y0, y1 = _extent(torch.any(self.tensor, dim=2))
        nonempty = self.nonempty().cpu()
        boxes[nonempty] = torch.stack([x0, y0, x1, y1], dim=1).to(boxes)[nonempty]
        return Boxes(boxes)

    @staticmethod
    def cat(bitmasks_list: List["BitMasks"]) -> "BitMasks":
        assert isinstance(bitmasks_list, (list, tuple))
        assert len(bitmasks_list) > 0
        assert all(isinstance(bitmask, BitMasks) for bitmask in bitmasks_list)

        return type(bitmasks_list[0])(torch.cat([bm.tensor for bm in bitmasks_list], dim=0))


class PolygonMasks:
    """
    The masks of the instances of one image as polygons, always on the CPU: `polygons` is a
    list[list[ndarray]], per instance its polygons, each a float64 vector
    [x0, y0, x1, y1, ..., xn, yn] (n >= 3).
    """

    def __init__(self, polygons: List[List[Union[torch.Tensor, np.ndarray]]]):
        if not isinstance(polygons, list):
            raise ValueError(
                "Cannot create PolygonMasks: Expect a list of list of polygons per image. "
                "Got '{}' instead.".format(type(polygons))
            )

        def to_array(t: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
            if isinstance(t, torch.Tensor):
                t = t.cpu().numpy()
            return np.asarray(t).astype("float64")

        self.polygons: List[List[np.ndarray]] = []
        for polygons_per_instance in polygons:
            if not isinstance(polygons_per_instance, list):
                raise ValueError(
                    "Cannot create polygons: Expect a list of polygons per instance. "
                    "Got '{}' instead.".format(type(polygons_per_instance))
                )
            arrays = [to_array(p) for p in polygons_per_instance]
            for polygon in arrays:
                if len(polygon) % 2 != 0 or len(polygon) < 6:
                    raise ValueError(f"Cannot create a polygon from {len(polygon)} coordinates.")
            self.polygons.append(arrays)

    def to(self, *args: Any, **kwargs: Any) -> "PolygonMasks":
        return self

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def get_bounding_boxes(self) -> Boxes:
        """Tight boxes around the polygons; their maxima are never below 0."""
        boxes = torch.zeros(len(self.polygons), 4, dtype=torch.float32)
        for box, polygons_per_instance in zip(boxes, self.polygons):
            if len(polygons_per_instance) == 0:
                box[:2] = float("inf")
                continue
            coords = torch.from_numpy(np.concatenate(polygons_per_instance)).view(-1, 2)
            coords = coords.to(dtype=torch.float32)
            box[:2] = coords.min(dim=0).values
            box[2:] = coords.max(dim=0).values.clamp(min=0)
        return Boxes(boxes)

    def nonempty(self) -> torch.Tensor:
        """Whether each instance has any polygon."""
        keep = [len(polygon) > 0 for polygon in self.polygons]
        return torch.from_numpy(np.asarray(keep, dtype=bool))

    def __getitem__(self, item: Union[int, slice, List[int], torch.BoolTensor]) -> "PolygonMasks":
        """
        Indexes the instances: an int (keeps one), a slice, a list of indices, an index
        tensor or a bool mask.
        """
        if isinstance(item, int):
            selected_polygons = [self.polygons[item]]
        elif isinstance(item, slice):
            selected_polygons = self.polygons[item]
        elif isinstance(item, (list, torch.Tensor)):
            if isinstance(item, torch.Tensor):
                if item.dtype == torch.bool:
                    assert item.dim() == 1, item.shape
                    item = item.nonzero().squeeze(1)
                elif item.dtype not in [torch.int32, torch.int64]:
                    raise ValueError("Unsupported tensor dtype={} for indexing!".format(item.dtype))
                item = item.cpu().numpy().tolist()
            selected_polygons = [self.polygons[i] for i in item]
        return PolygonMasks(selected_polygons)

    def __iter__(self) -> Iterator[List[np.ndarray]]:
        return iter(self.polygons)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(num_instances={len(self.polygons)})"

    def __len__(self) -> int:
        return len(self.polygons)

    def crop_and_resize(self, boxes: torch.Tensor, mask_size: int) -> torch.Tensor:
        """
        Rasterizes each mask within its box (Nx4): bool (N, mask_size, mask_size) on the
        device of the boxes, e.g. as Mask R-CNN training targets.
        """
        assert len(boxes) == len(self), "{} != {}".format(len(boxes), len(self))

        device = boxes.device
        # The many small arrays of polygons are processed on the CPU.
        boxes = boxes.to(torch.device("cpu"))

        results = [
            rasterize_polygons_within_box(poly, box.numpy(), mask_size)
            for poly, box in zip(self.polygons, boxes)
        ]
        if len(results) == 0:
            return torch.empty(0, mask_size, mask_size, dtype=torch.bool, device=device)
        return torch.stack(results, dim=0).to(device=device)

    def area(self):
        """The area of each instance: the sum of the areas of its polygons."""
        return torch.tensor(
            [
                sum(polygon_area(p[0::2], p[1::2]) for p in polygons_per_instance)
                for polygons_per_instance in self.polygons
            ]
        )

    @staticmethod
    def cat(polymasks_list: List["PolygonMasks"]) -> "PolygonMasks":
        assert isinstance(polymasks_list, (list, tuple))
        assert len(polymasks_list) > 0
        assert all(isinstance(polymask, PolygonMasks) for polymask in polymasks_list)

        return type(polymasks_list[0])(
            list(itertools.chain.from_iterable(pm.polygons for pm in polymasks_list))
        )


class ROIMasks:
    """
    N masks (N, M, M), each defined within an ROI box; pasting them into their boxes gives
    full-image bitmasks.
    """

    def __init__(self, tensor: torch.Tensor):
        if tensor.dim() != 3:
            raise ValueError("ROIMasks must take a masks of 3 dimension.")
        self.tensor = tensor

    def to(self, device: torch.device) -> "ROIMasks":
        return ROIMasks(self.tensor.to(device))

    @property
    def device(self) -> device:
        return self.tensor.device

    def __len__(self):
        return self.tensor.shape[0]

    def __getitem__(self, item) -> "ROIMasks":
        """Indexes with a slice or a bool vector; the result has to stay 3D."""
        t = self.tensor[item]
        if t.dim() != 3:
            raise ValueError(
                f"Indexing on ROIMasks with {item} returns a tensor with shape {t.shape}!"
            )
        return ROIMasks(t)

    @torch.jit.unused
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(num_instances={len(self.tensor)})"

    @torch.jit.unused
    def to_bitmasks(self, boxes: torch.Tensor, height, width, threshold=0.5):
        """
        Args: see documentation of :func:`paste_masks_in_image`.
        """
        from detectron2.layers.mask_ops import (
            paste_masks_in_image,
            _paste_masks_tensor_shape,
        )

        if not torch.jit.is_tracing():
            paste_func = retry_if_cuda_oom(paste_masks_in_image)
        elif isinstance(height, torch.Tensor):
            paste_func = _paste_masks_tensor_shape
        else:
            paste_func = paste_masks_in_image
        bitmasks = paste_func(self.tensor, boxes.tensor, (height, width), threshold=threshold)
        return BitMasks(bitmasks)
