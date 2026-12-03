#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import copy
import json
import numpy as np
import os
import sys
import pycocotools.mask as mask_utils

from detectron2.utils.env import seed_all_rng
from detectron2.utils.file_io import PathManager


def get_point_annotations(input_filename, output_filename, num_points_per_instance):
    with PathManager.open(input_filename, "r") as f:
        coco_json = json.load(f)

    coco_annos = coco_json.pop("annotations")
    coco_points_json = copy.deepcopy(coco_json)
    imgs = {img["id"]: img for img in coco_json["images"]}

    new_annos = []
    for ann in coco_annos:
        img = imgs[ann["image_id"]]
        h, w = img["height"], img["width"]
        segm = ann.pop("segmentation")
        if type(segm) is list:
            # Polygons: the parts of the object are merged into one mask.
            rle = mask_utils.merge(mask_utils.frPyObjects(segm, h, w))
        elif type(segm["counts"]) is list:
            rle = mask_utils.frPyObjects(segm, h, w)
        else:
            rle = segm
        mask = mask_utils.decode(rle)
        new_ann = copy.deepcopy(ann)
        # Uniform points in the box, as integer (x, y) pixel coordinates.
        box = ann["bbox"]
        points = np.random.rand(num_points_per_instance, 2)
        points[:, 0] = points[:, 0] * box[2]
        points[:, 1] = points[:, 1] * box[3]
        points[:, 0] += box[0]
        points[:, 1] += box[1]
        points = np.floor(points).astype(int)
        assert (points >= 0).all(), (points, mask.shape)
        assert (points[:, 0] < w).all(), (points, mask.shape)
        assert (points[:, 1] < h).all(), (points, mask.shape)
        new_ann["point_coords"] = points.tolist()
        new_ann["point_labels"] = mask[points[:, 1], points[:, 0]].tolist()
        new_annos.append(new_ann)
    coco_points_json["annotations"] = new_annos

    with PathManager.open(output_filename, "w") as f:
        json.dump(coco_points_json, f)

    print("{} is modified and stored in {}.".format(input_filename, output_filename))


if __name__ == "__main__":
    # Usage: prepare_coco_point_annotations_without_masks.py NUM_POINTS_PER_INSTANCE [NUM_VERSIONS]
    seed_all_rng(12345)

    assert len(sys.argv) >= 2, "Please provide number of points to sample per instance"
    dataset_dir = os.path.join(os.getenv("DETECTRON2_DATASETS", "datasets"), "coco/annotations")
    num_points_per_instance = int(sys.argv[1])
    repeat = int(sys.argv[2]) if len(sys.argv) == 3 else 1
    s = "instances_train2017"
    for version in range(repeat):
        print(
            "Start sampling {} points per instance for annotations {}.".format(
                num_points_per_instance, s
            )
        )
        get_point_annotations(
            os.path.join(dataset_dir, "{}.json".format(s)),
            os.path.join(
                dataset_dir,
                "{}_n{}_v{}_without_masks.json".format(s, num_points_per_instance, version + 1),
            ),
            num_points_per_instance,
        )
