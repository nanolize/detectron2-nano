# Copyright (c) Facebook, Inc. and its affiliates.
import torch
from torch.nn import functional as F

from detectron2.layers import cat, shapes_to_tensor
from detectron2.structures.masks import BitMasks
from detectron2.structures.boxes import Boxes

# Shapes in this module: N regions (RoIs or images) in a batch, R RoIs over all images,
# P points. Normalized point coordinates are (x, y) in [0, 1] x [0, 1].


def point_sample(input, point_coords, **kwargs):
    """
    F.grid_sample for normalized coordinates.

    Args:
        input (Tensor): (N, C, H, W).
        point_coords (Tensor): (N, P, 2) or (N, Hgrid, Wgrid, 2).

    Returns:
        Tensor: (N, C, P) or (N, C, Hgrid, Wgrid).
    """
    flat = point_coords.dim() == 3
    if flat:
        point_coords = point_coords.unsqueeze(2)
    output = F.grid_sample(input, 2.0 * point_coords - 1.0, **kwargs)
    return output.squeeze(3) if flat else output


def generate_regular_grid_point_coords(R, side_size, device):
    """Returns (R, side_size^2, 2) coordinates of a regular grid in each of R regions."""
    aff = torch.tensor([[[0.5, 0, 0.5], [0, 0.5, 0.5]]], device=device)
    r = F.affine_grid(aff, torch.Size((1, 1, side_size, side_size)), align_corners=False)
    return r.view(1, -1, 2).expand(R, -1, -1)


def get_uncertain_point_coords_with_randomness(
    coarse_logits, uncertainty_func, num_points, oversample_ratio, importance_sample_ratio
):
    """
    Samples `num_points` points per region: the most uncertain ones of
    num_points * oversample_ratio random points for the share `importance_sample_ratio`,
    random ones for the rest.

    Args:
        coarse_logits (Tensor): (N, C, Hmask, Wmask) or (N, 1, Hmask, Wmask).
        uncertainty_func: maps point logits (N, C, P) or (N, 1, P) to uncertainties (N, 1, P).

    Returns:
        Tensor: (N, P, 2).
    """
    assert oversample_ratio >= 1
    assert importance_sample_ratio <= 1 and importance_sample_ratio >= 0
    num_boxes = coarse_logits.shape[0]
    device = coarse_logits.device
    num_sampled = int(num_points * oversample_ratio)
    point_coords = torch.rand(num_boxes, num_sampled, 2, device=device)
    # The uncertainty has to be computed from the sampled logits: interpolating the
    # uncertainties of the coarse grid gives other values.
    point_uncertainties = uncertainty_func(
        point_sample(coarse_logits, point_coords, align_corners=False)
    )
    num_uncertain_points = int(importance_sample_ratio * num_points)
    num_random_points = num_points - num_uncertain_points
    idx = torch.topk(point_uncertainties[:, 0, :], k=num_uncertain_points, dim=1)[1]
    idx += num_sampled * torch.arange(num_boxes, dtype=torch.long, device=device)[:, None]
    point_coords = point_coords.view(-1, 2)[idx.view(-1), :].view(
        num_boxes, num_uncertain_points, 2
    )
    if num_random_points > 0:
        point_coords = cat(
            [point_coords, torch.rand(num_boxes, num_random_points, 2, device=device)], dim=1
        )
    return point_coords


def get_uncertain_point_coords_on_grid(uncertainty_map, num_points):
    """
    Args:
        uncertainty_map (Tensor): (N, 1, H, W) uncertainties on a regular grid.

    Returns:
        Tensor: (N, P) indices in [0, H x W) of the most uncertain points, P <= num_points.
        Tensor: (N, P, 2) their normalized coordinates.
    """
    R, _, H, W = uncertainty_map.shape
    h_step = 1.0 / float(H)
    w_step = 1.0 / float(W)

    num_points = min(H * W, num_points)
    point_indices = torch.topk(uncertainty_map.view(R, H * W), k=num_points, dim=1)[1]
    point_coords = torch.zeros(R, num_points, 2, dtype=torch.float, device=uncertainty_map.device)
    point_coords[:, :, 0] = w_step / 2.0 + (point_indices % W).to(torch.float) * w_step
    point_coords[:, :, 1] = h_step / 2.0 + (point_indices // W).to(torch.float) * h_step
    return point_indices, point_coords


def scatter_point_logits(logits, point_indices, point_logits):
    """Writes (N, C, P) point logits at the (N, P) grid indices of (N, C, H, W) logits."""
    N, C, H, W = logits.shape
    point_indices = point_indices.unsqueeze(1).expand(-1, C, -1)
    return logits.reshape(N, C, H * W).scatter_(2, point_indices, point_logits).view(N, C, H, W)


def point_sample_fine_grained_features(features_list, feature_scales, boxes, point_coords):
    """
    Args:
        features_list (list[Tensor]): feature maps, with their scales in `feature_scales`.
        boxes (list[Boxes]): the boxes of each image, R in total.
        point_coords (Tensor): (R, P, 2), normalized by the boxes.

    Returns:
        Tensor: (R, C, P) features of the points, concatenated over the feature maps.
        Tensor: (R, P, 2) coordinates of the points in the image.
    """
    cat_boxes = Boxes.cat(boxes)
    num_boxes = [b.tensor.size(0) for b in boxes]

    point_coords_wrt_image = get_point_coords_wrt_image(cat_boxes.tensor, point_coords)

    point_features = []
    for idx_img, coords in enumerate(torch.split(point_coords_wrt_image, num_boxes)):
        per_image = []
        for feature_map, feature_scale in zip(features_list, feature_scales):
            h, w = feature_map.shape[-2:]
            scale = shapes_to_tensor([w, h]) / feature_scale
            sampled = point_sample(
                feature_map[idx_img].unsqueeze(0),
                (coords / scale.to(feature_map.device)).unsqueeze(0),
                align_corners=False,
            )
            per_image.append(sampled.squeeze(0).transpose(1, 0))
        point_features.append(cat(per_image, dim=1))

    return cat(point_features, dim=0), point_coords_wrt_image


def get_point_coords_wrt_image(boxes_coords, point_coords):
    """Maps (R, P, 2) coordinates normalized by the (R, 4) boxes to image coordinates."""
    with torch.no_grad():
        ret = point_coords.clone()
        ret[:, :, 0] = ret[:, :, 0] * (boxes_coords[:, None, 2] - boxes_coords[:, None, 0])
        ret[:, :, 1] = ret[:, :, 1] * (boxes_coords[:, None, 3] - boxes_coords[:, None, 1])
        ret[:, :, 0] += boxes_coords[:, None, 0]
        ret[:, :, 1] += boxes_coords[:, None, 1]
    return ret


def sample_point_labels(instances, point_coords):
    """
    Args:
        instances (list[Instances]): per image, with gt_masks as BitMasks; R in total.
        point_coords (Tensor): (R, P, 2) in absolute image coordinates.

    Returns:
        Tensor: (R, P) labels interpolated from the ground truth masks.
    """
    with torch.no_grad():
        gt_mask_logits = []
        point_coords_splits = torch.split(point_coords, [len(x) for x in instances])
        for instances_per_image, coords in zip(instances, point_coords_splits):
            if len(instances_per_image) == 0:
                continue
            gt_masks = instances_per_image.gt_masks
            assert isinstance(
                gt_masks, BitMasks
            ), "Point head works with GT in 'bitmask' format. Set INPUT.MASK_FORMAT to 'bitmask'."

            h, w = gt_masks.image_size
            scale = torch.tensor([w, h], dtype=torch.float, device=gt_masks.tensor.device)
            gt_mask_logits.append(
                point_sample(
                    gt_masks.tensor.to(torch.float32).unsqueeze(1),
                    coords / scale,
                    align_corners=False,
                ).squeeze(1)
            )

    return cat(gt_mask_logits)
