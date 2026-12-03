# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import torch

from detectron2.layers import cat


def get_point_coords_from_point_annotation(instances):
    """
    Args:
        instances (list[Instances]): per image, with gt_point_coords, gt_point_labels and
            proposal_boxes; R in total.

    Returns:
        Tensor: (R, P, 2) point coordinates normalized by the proposal boxes.
        Tensor: (R, P) labels: 1 object, 0 background, -1 ignored (outside of the box).
    """
    point_coords_list = []
    point_labels_list = []
    for instances_per_image in instances:
        if len(instances_per_image) == 0:
            continue
        point_coords = get_point_coords_wrt_box(
            instances_per_image.proposal_boxes.tensor,
            instances_per_image.gt_point_coords.to(torch.float32),
        )
        point_labels = instances_per_image.gt_point_labels.to(torch.float32).clone()
        point_labels[((point_coords < 0) | (point_coords > 1)).any(dim=2)] = -1

        point_coords_list.append(point_coords)
        point_labels_list.append(point_labels)

    return cat(point_coords_list, dim=0), cat(point_labels_list, dim=0)


def get_point_coords_wrt_box(boxes_coords, point_coords):
    """Maps (R, P, 2) image coordinates to coordinates normalized by the (R, 4) boxes."""
    with torch.no_grad():
        ret = point_coords.clone()
        ret[:, :, 0] -= boxes_coords[:, None, 0]
        ret[:, :, 1] -= boxes_coords[:, None, 1]
        ret[:, :, 0] = ret[:, :, 0] / (boxes_coords[:, None, 2] - boxes_coords[:, None, 0])
        ret[:, :, 1] = ret[:, :, 1] / (boxes_coords[:, None, 3] - boxes_coords[:, None, 1])
    return ret
