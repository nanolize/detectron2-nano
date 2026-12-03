"""Stands for tests/data/test_coco.py::TestConvertCOCO::test_convert_to_coco.

The original converts the registered dataset with convert_to_coco_dict, which the public
interface does not give; convert_to_coco_json does the same conversion and writes the result.
"""

import json

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets.coco import convert_to_coco_json
from detectron2.structures import BoxMode


def generate_data():
    record = {
        "file_name": "test",
        "image_id": 0,
        "height": 100,
        "width": 100,
        "annotations": [
            {
                "bbox": [10, 10, 10, 10, 5],
                "bbox_mode": BoxMode.XYWHA_ABS,
                "category_id": 0,
                "iscrowd": 0,
            },
            {
                "bbox": [15, 15, 3, 3],
                "bbox_mode": BoxMode.XYXY_ABS,
                "category_id": 0,
                "iscrowd": 0,
            },
        ],
    }

    return [record]


def test_convert_to_coco(tmp_path):
    output_file = str(tmp_path / "test_dataset_coco_format.json")
    DatasetCatalog.register("test_dataset", lambda: generate_data())
    try:
        MetadataCatalog.get("test_dataset").set(thing_classes=["test_label"])
        convert_to_coco_json("test_dataset", output_file)
    finally:
        DatasetCatalog.pop("test_dataset")
        MetadataCatalog.pop("test_dataset")

    # the conversion went through for the rotated and for the axis-aligned box
    with open(output_file, encoding="utf-8") as f:
        coco_dict = json.load(f)
    assert len(coco_dict["images"]) == 1
    assert len(coco_dict["annotations"]) == 2
    assert coco_dict["categories"] == [{"id": 0, "name": "test_label"}]
    assert "test_dataset" not in DatasetCatalog.list()
    assert "test_dataset" not in MetadataCatalog.list()
