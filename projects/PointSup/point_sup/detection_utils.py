# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import numpy as np
import torch

from detectron2.data import detection_utils as base


def annotations_to_instances(annos, image_size, sample_points=0):
    """
    Like detection_utils.annotations_to_instances, with the fields "gt_point_coords" and
    "gt_point_labels" for point annotations; `sample_points` > 0 draws that many points
    of each instance at random.
    """
    target = base.annotations_to_instances(annos, image_size)

    assert ("point_coords" in annos[0]) == ("point_labels" in annos[0])

    if len(annos) and "point_labels" in annos[0]:
        point_coords = []
        point_labels = []
        for anno in annos:
            coords = np.array(anno["point_coords"])
            labels = np.array(anno["point_labels"])
            if sample_points > 0:
                num_points = coords.shape[0]
                indices = np.random.choice(
                    num_points, sample_points, replace=num_points < sample_points
                ).astype(int)
                coords = coords[indices]
                labels = labels[indices]
                assert coords.shape[0] == labels.size
            point_coords.append(torch.from_numpy(coords))
            point_labels.append(torch.from_numpy(labels))

        target.gt_point_coords = torch.stack(point_coords)
        target.gt_point_labels = torch.stack(point_labels)

    return target


def transform_instance_annotations(
    annotation, transforms, image_size, *, keypoint_hflip_indices=None
):
    """
    Like detection_utils.transform_instance_annotations, and applies `transforms` to
    "point_coords"; points that leave the image get the label -1.
    """
    annotation = base.transform_instance_annotations(
        annotation, transforms, image_size, keypoint_hflip_indices
    )

    assert ("point_coords" in annotation) == ("point_labels" in annotation)
    if "point_coords" in annotation and "point_labels" in annotation:
        point_coords = transforms.apply_coords(annotation["point_coords"])
        point_labels = np.array(annotation["point_labels"]).astype(float)

        inside = (point_coords >= np.array([0, 0])) & (point_coords <= np.array(image_size[::-1]))
        point_labels[~inside.all(axis=1)] = -1

        annotation["point_coords"] = point_coords
        annotation["point_labels"] = point_labels

    return annotation
