import numpy as np
from typing import Tuple
import torch
from PIL import Image
from torch.nn import functional as F

__all__ = ["paste_masks_in_image"]


BYTES_PER_FLOAT = 4
GPU_MEM_LIMIT = 1024**3  # bytes


def _do_paste_mask(masks, boxes, img_h: int, img_w: int, skip_empty: bool = True):
    """
    Samples masks (N, 1, H, W) into their boxes (N, 4) on the image grid. Returns the pasted
    masks (N, img_h, img_w) and (). With `skip_empty`, a CPU optimization, only the region
    that bounds all boxes is computed, and its (y, x) slices are returned as well.
    """
    device = masks.device

    if skip_empty and not torch.jit.is_scripting():
        x0_int, y0_int = torch.clamp(boxes.min(dim=0).values.floor()[:2] - 1, min=0).to(
            dtype=torch.int32
        )
        x1_int = torch.clamp(boxes[:, 2].max().ceil() + 1, max=img_w).to(dtype=torch.int32)
        y1_int = torch.clamp(boxes[:, 3].max().ceil() + 1, max=img_h).to(dtype=torch.int32)
    else:
        x0_int, y0_int = 0, 0
        x1_int, y1_int = img_w, img_h
    x0, y0, x1, y1 = torch.split(boxes, 1, dim=1)  # each is Nx1

    N = masks.shape[0]

    # Pixel centers, normalized to [-1, 1] within each box: shapes (N, h) and (N, w).
    img_y = torch.arange(y0_int, y1_int, device=device, dtype=torch.float32) + 0.5
    img_x = torch.arange(x0_int, x1_int, device=device, dtype=torch.float32) + 0.5
    img_y = (img_y - y0) / (y1 - y0) * 2 - 1
    img_x = (img_x - x0) / (x1 - x0) * 2 - 1

    gx = img_x[:, None, :].expand(N, img_y.size(1), img_x.size(1))
    gy = img_y[:, :, None].expand(N, img_y.size(1), img_x.size(1))
    grid = torch.stack([gx, gy], dim=3)

    if not torch.jit.is_scripting():
        if not masks.dtype.is_floating_point:
            masks = masks.float()
    img_masks = F.grid_sample(masks, grid.to(masks.dtype), align_corners=False)

    if skip_empty and not torch.jit.is_scripting():
        return img_masks[:, 0], (slice(y0_int, y1_int), slice(x0_int, x1_int))
    else:
        return img_masks[:, 0], ()


# `boxes` is annotated as a Tensor (not Boxes) so that the function can be scripted.
@torch.jit.script_if_tracing
def paste_masks_in_image(
    masks: torch.Tensor, boxes: torch.Tensor, image_shape: Tuple[int, int], threshold: float = 0.5
):
    """
    Pastes square masks (Bimg, M, M) with values in [0, 1] into an image of image_shape
    (height, width), each into its XYXY box of `boxes` (Boxes or Tensor of Bimg boxes).

    Returns (Bimg, Himage, Wimage) masks: bool after binarizing at `threshold`, or uint8
    soft masks in [0, 255] for a negative threshold.
    """

    assert masks.shape[-1] == masks.shape[-2], "Only square mask predictions are supported"
    N = len(masks)
    if N == 0:
        return masks.new_empty((0,) + image_shape, dtype=torch.uint8)
    if not isinstance(boxes, torch.Tensor):
        boxes = boxes.tensor
    device = boxes.device
    assert len(boxes) == N, boxes.shape

    img_h, img_w = image_shape

    if device.type == "cpu" or torch.jit.is_scripting():
        # The CPU is fastest pasting one mask at a time into its own region.
        num_chunks = N
    else:
        # GPUs take as many masks at once as the memory limit allows.
        # int(): shapes may be tensors in tracing.
        num_chunks = int(np.ceil(N * int(img_h) * int(img_w) * BYTES_PER_FLOAT / GPU_MEM_LIMIT))
        assert (
            num_chunks <= N
        ), "Default GPU_MEM_LIMIT in mask_ops.py is too small; try increasing it"
    chunks = torch.chunk(torch.arange(N, device=device), num_chunks)

    img_masks = torch.zeros(
        N, img_h, img_w, device=device, dtype=torch.bool if threshold >= 0 else torch.uint8
    )
    for inds in chunks:
        masks_chunk, spatial_inds = _do_paste_mask(
            masks[inds, None, :, :], boxes[inds], img_h, img_w, skip_empty=device.type == "cpu"
        )

        if threshold >= 0:
            masks_chunk = (masks_chunk >= threshold).to(dtype=torch.bool)
        else:
            masks_chunk = (masks_chunk * 255).to(dtype=torch.uint8)

        if torch.jit.is_scripting():  # no region slices in scripting
            img_masks[inds] = masks_chunk
        else:
            img_masks[(inds,) + spatial_inds] = masks_chunk
    return img_masks


def paste_mask_in_image_old(mask, box, img_h, img_w, threshold):
    """
    Detectron1's pasting of one (M, M) mask into an (img_h, img_w) uint8 image. It truncates
    the XYXY box to integer pixels, so its quantization error is larger; it is meant for
    masks padded with pad_masks and boxes scaled with scale_boxes.
    """
    box = box.to(dtype=torch.int32)
    # Numbers of pixel samples: a box from x0=0.7 to x1=4.3 covers the 5 pixels 0..4.
    samples_w = box[2] - box[0] + 1
    samples_h = box[3] - box[1] + 1

    mask = Image.fromarray(mask.cpu().numpy())
    mask = np.asarray(mask.resize((samples_w, samples_h), resample=Image.BILINEAR))

    if threshold >= 0:
        mask = torch.from_numpy(np.array(mask > threshold, dtype=np.uint8))
    else:
        mask = torch.from_numpy(mask * 255).to(torch.uint8)

    im_mask = torch.zeros((img_h, img_w), dtype=torch.uint8)
    x_0 = max(box[0], 0)
    x_1 = min(box[2] + 1, img_w)
    y_0 = max(box[1], 0)
    y_1 = min(box[3] + 1, img_h)

    im_mask[y_0:y_1, x_0:x_1] = mask[
        (y_0 - box[1]) : (y_1 - box[1]), (x_0 - box[0]) : (x_1 - box[0])
    ]
    return im_mask


def pad_masks(masks, padding):
    """Zero-pads (B, M, M) masks by `padding` cells per side; returns them and the size ratio."""
    B, M = masks.shape[0], masks.shape[-1]
    padded_size = M + 2 * padding
    padded_masks = masks.new_zeros((B, padded_size, padded_size))
    padded_masks[:, padding:-padding, padding:-padding] = masks
    return padded_masks, float(padded_size) / M


def scale_boxes(boxes, scale):
    """Scales (B, 4) XYXY boxes around their centers."""
    w_half = (boxes[:, 2] - boxes[:, 0]) * 0.5 * scale
    h_half = (boxes[:, 3] - boxes[:, 1]) * 0.5 * scale
    x_c = (boxes[:, 2] + boxes[:, 0]) * 0.5
    y_c = (boxes[:, 3] + boxes[:, 1]) * 0.5

    scaled_boxes = torch.zeros_like(boxes)
    scaled_boxes[:, 0] = x_c - w_half
    scaled_boxes[:, 2] = x_c + w_half
    scaled_boxes[:, 1] = y_c - h_half
    scaled_boxes[:, 3] = y_c + h_half
    return scaled_boxes


@torch.jit.script_if_tracing
def _paste_masks_tensor_shape(
    masks: torch.Tensor,
    boxes: torch.Tensor,
    image_shape: Tuple[torch.Tensor, torch.Tensor],
    threshold: float = 0.5,
):
    """paste_masks_in_image for a tensor image_shape (tracing): the int conversion is scripted."""
    return paste_masks_in_image(masks, boxes, (int(image_shape[0]), int(image_shape[1])), threshold)
