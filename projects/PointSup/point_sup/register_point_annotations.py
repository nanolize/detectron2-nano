# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import os

from detectron2.data.catalog import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets.coco import load_coco_json

try:
    from detectron2.data.datasets.builtin_meta import _get_builtin_metadata
except ImportError:
    from detectron2.data.datasets.builtin import _get_builtin_metadata


def register_coco_instances_with_points(name, metadata, json_file, image_root):
    """
    Registers a COCO format dataset whose annotations have "point_coords" and
    "point_labels" in place of "segmentation".
    """
    assert isinstance(name, str), name
    assert isinstance(json_file, (str, os.PathLike)), json_file
    assert isinstance(image_root, (str, os.PathLike)), image_root
    DatasetCatalog.register(
        name, lambda: load_coco_json(json_file, image_root, name, ["point_coords", "point_labels"])
    )
    MetadataCatalog.get(name).set(
        json_file=json_file, image_root=image_root, evaluator_type="coco", **metadata
    )


_PREDEFINED_SPLITS_COCO = {
    "coco": {
        "coco_2017_train_points_n10_v1_without_masks": (
            "coco/train2017",
            "coco/annotations/instances_train2017_n10_v1_without_masks.json",
        ),
    }
}


def register_all_coco_train_points(root):
    for dataset_name, splits_per_dataset in _PREDEFINED_SPLITS_COCO.items():
        for key, (image_root, json_file) in splits_per_dataset.items():
            register_coco_instances_with_points(
                key,
                _get_builtin_metadata(dataset_name),
                os.path.join(root, json_file) if "://" not in json_file else json_file,
                os.path.join(root, image_root),
            )


# Registers at import as a submodule of the package only.
if __name__.endswith(".register_point_annotations"):
    register_all_coco_train_points(os.getenv("DETECTRON2_DATASETS", "datasets"))
