# Migrated from tests/layers/test_roi_align.py::ROIAlignTest::test_grid_sample_equivalence.
# The reference (regular grid of points inside the box, bilinear sampling with
# torch's grid_sample, average pooling) is written here with torch alone.
import numpy as np
import torch
from torch.nn import functional as F

from detectron2.layers.roi_align import ROIAlign


def simple_roialign(img, box, resolution, sampling_ratio=0, aligned=True):
    """
    RoiAlign with scale 1.0.
    """
    if isinstance(resolution, int):
        resolution = (resolution, resolution)
    op = ROIAlign(resolution, 1.0, sampling_ratio, aligned=aligned)
    input = torch.from_numpy(img[None, None, :, :].astype("float32"))

    rois = [0] + list(box)
    rois = torch.from_numpy(np.asarray(rois)[None, :].astype("float32"))
    output = op.forward(input, rois)
    return output[0, 0]


def generate_regular_grid_point_coords(R, side_size, device):
    # regular square grid of points in [0, 1] x [0, 1], shape (R, side_size^2, 2)
    aff = torch.tensor([[[0.5, 0, 0.5], [0, 0.5, 0.5]]], device=device)
    r = F.affine_grid(aff, torch.Size((1, 1, side_size, side_size)), align_corners=False)
    return r.view(1, -1, 2).expand(R, -1, -1)


def get_point_coords_wrt_image(boxes_coords, point_coords):
    # box-normalized point coordinates -> image coordinates
    with torch.no_grad():
        point_coords_wrt_image = point_coords.clone()
        point_coords_wrt_image[:, :, 0] = point_coords_wrt_image[:, :, 0] * (
            boxes_coords[:, None, 2] - boxes_coords[:, None, 0]
        )
        point_coords_wrt_image[:, :, 1] = point_coords_wrt_image[:, :, 1] * (
            boxes_coords[:, None, 3] - boxes_coords[:, None, 1]
        )
        point_coords_wrt_image[:, :, 0] += boxes_coords[:, None, 0]
        point_coords_wrt_image[:, :, 1] += boxes_coords[:, None, 1]
    return point_coords_wrt_image


def point_sample(input, point_coords, **kwargs):
    # grid_sample for point coordinates in [0, 1] x [0, 1]
    add_dim = False
    if point_coords.dim() == 3:
        add_dim = True
        point_coords = point_coords.unsqueeze(2)
    output = F.grid_sample(input, 2.0 * point_coords - 1.0, **kwargs)
    if add_dim:
        output = output.squeeze(3)
    return output


def grid_sample_roi_align(input, boxes, output_size, scale, sampling_ratio):
    # unlike true roi_align, this does not support different batch_idx
    N, C, H, W = input.shape
    R = len(boxes)
    assert N == 1
    boxes = boxes * scale
    grid = generate_regular_grid_point_coords(R, output_size * sampling_ratio, device=boxes.device)
    coords = get_point_coords_wrt_image(boxes, grid)
    coords = coords / torch.as_tensor([W, H], device=coords.device)  # R, s^2, 2
    res = point_sample(input, coords.unsqueeze(0), align_corners=False)  # 1,C, R,s^2
    res = (
        res.squeeze(0)
        .permute(1, 0, 2)
        .reshape(R, -1, output_size * sampling_ratio, output_size * sampling_ratio)
    )
    res = F.avg_pool2d(res, sampling_ratio)
    return res


def test_grid_sample_equivalence():
    H, W = 30, 30
    input = np.random.rand(H, W).astype("float32") * 100
    box = [10, 10, 20, 20]
    for ratio in [1, 2, 3]:
        output = simple_roialign(input, box, (5, 5), sampling_ratio=ratio)
        output_grid_sample = grid_sample_roi_align(
            torch.from_numpy(input[None, None, :, :]).float(),
            torch.as_tensor(box).float()[None, :],
            5,
            1.0,
            ratio,
        )
        assert torch.allclose(output, output_grid_sample)
