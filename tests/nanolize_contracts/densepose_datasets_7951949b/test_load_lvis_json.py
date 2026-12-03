"""densepose.data.datasets.lvis.load_lvis_json on tiny annotation files."""

import copy
import json
import logging
import os
import sys

import pytest

try:
    import densepose  # noqa: F401
except ImportError:  # the DensePose project is not installed: take it from the repository
    REPOSITORY = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
    )
    sys.path.insert(0, os.path.join(REPOSITORY, "projects", "DensePose"))
    sys.path.append(REPOSITORY)

from densepose.data.datasets.lvis import load_lvis_json  # noqa: E402
from detectron2.data import MetadataCatalog  # noqa: E402
from detectron2.data.datasets import get_lvis_instances_meta  # noqa: E402
from detectron2.structures import BoxMode  # noqa: E402

CATEGORIES = [{"id": 5, "name": "five"}, {"id": 9, "name": "nine"}]
URL = "http://images.cocodataset.org/"


def image(image_id, url_path, height=10, width=20, **extra):
    data = {"id": image_id, "coco_url": URL + url_path, "height": height, "width": width}
    data.update(extra)
    return data


def write_json(tmp_path, content, name="annotations.json"):
    path = tmp_path / name
    path.write_text(json.dumps(content), encoding="utf-8")
    return str(path)


def test_images_and_annotations_are_combined_into_records(tmp_path):
    content = {
        "images": [
            image(
                7,
                "train2017/000000000007.jpg",
                4,
                6,
                neg_category_ids=[3, 8],
                not_exhaustive_category_ids=[4],
            ),
            image(3, "val2017/000000000003.jpg"),
        ],
        "annotations": [
            {"id": 11, "image_id": 3, "category_id": 5, "bbox": [1, 2, 3, 4], "area": 12},
            {"id": 12, "image_id": 7, "category_id": 9, "bbox": [0.5, 0, 2, 2.5], "iscrowd": 1},
            {"id": 13, "image_id": 3, "category_id": 9, "bbox": [5, 5, 1, 1], "iscrowd": 0},
        ],
        "categories": CATEGORIES,
    }
    records = load_lvis_json(write_json(tmp_path, content), "root/coco_", "nz_dp_lvis_v1_basic")
    assert records == [
        {
            "file_name": "root/coco_val2017/000000000003.jpg",
            "height": 10,
            "width": 20,
            "not_exhaustive_category_ids": [],
            "neg_category_ids": [],
            "image_id": 3,
            "dataset": "nz_dp_lvis_v1_basic",
            "annotations": [
                # without an iscrowd flag in the file the record says 0
                {
                    "bbox": [1, 2, 3, 4],
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "iscrowd": 0,
                    "category_id": 5,
                },
                {
                    "bbox": [5, 5, 1, 1],
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "iscrowd": 0,
                    "category_id": 9,
                },
            ],
        },
        {
            "file_name": "root/coco_train2017/000000000007.jpg",
            "height": 4,
            "width": 6,
            "not_exhaustive_category_ids": [4],
            "neg_category_ids": [3, 8],
            "image_id": 7,
            "dataset": "nz_dp_lvis_v1_basic",
            "annotations": [
                {
                    "bbox": [0.5, 0, 2, 2.5],
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "iscrowd": 1,
                    "category_id": 9,
                }
            ],
        },
    ]


def test_records_are_ordered_by_image_id(tmp_path):
    content = {
        "images": [
            image(30, "val2017/c.jpg"),
            image(2, "train2017/a.jpg"),
            image(100, "test2017/d.jpg"),
            image(11, "val2017/b.jpg"),
        ],
        "annotations": [],
        "categories": CATEGORIES,
    }
    records = load_lvis_json(write_json(tmp_path, content), "coco_", "nz_dp_lvis_v1_order")
    assert [r["image_id"] for r in records] == [2, 11, 30, 100]
    assert [r["file_name"] for r in records] == [
        "coco_train2017/a.jpg",
        "coco_val2017/b.jpg",
        "coco_val2017/c.jpg",
        "coco_test2017/d.jpg",
    ]
    assert [r["annotations"] for r in records] == [[], [], [], []]


def test_no_images_gives_empty_list(tmp_path):
    content = {"images": [], "annotations": [], "categories": []}
    records = load_lvis_json(write_json(tmp_path, content), "coco_", "nz_dp_lvis_v1_empty")
    assert records == []


def test_file_name_is_image_root_plus_split_folder_and_name_from_coco_url(tmp_path):
    content = {
        "images": [
            image(1, "train2017/000000155379.jpg"),
            {"id": 2, "coco_url": "https://other.host/a/b/val2017/x.png", "height": 1, "width": 2},
        ],
        "annotations": [],
        "categories": CATEGORIES,
    }
    path = write_json(tmp_path, content)
    # the split folder is appended to the root as text, with no separator in between
    prefix = load_lvis_json(path, "datasets/coco_", "nz_dp_lvis_v1_file_name")
    assert [r["file_name"] for r in prefix] == [
        "datasets/coco_train2017/000000155379.jpg",
        "datasets/coco_val2017/x.png",
    ]
    folder = load_lvis_json(path, "datasets/coco/", "nz_dp_lvis_v1_file_name")
    assert [r["file_name"] for r in folder] == [
        "datasets/coco/train2017/000000155379.jpg",
        "datasets/coco/val2017/x.png",
    ]
    no_root = load_lvis_json(path, "", "nz_dp_lvis_v1_file_name")
    assert [r["file_name"] for r in no_root] == ["train2017/000000155379.jpg", "val2017/x.png"]


def test_categories_metadata_is_the_builtin_lvis_v1_list(tmp_path):
    content = {
        "images": [image(1, "val2017/a.jpg")],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 9}],
        "categories": CATEGORIES,
    }
    name = "nz_dp_lvis_v1_categories"
    records = load_lvis_json(write_json(tmp_path, content), "coco_", name)
    categories = MetadataCatalog.get(name).categories
    # the categories come from the built-in LVIS metadata of the dataset name, numbered from 1,
    # and not from the "categories" of the file
    assert len(categories) == 1203
    assert sorted(categories) == list(range(1, 1204))
    assert categories[1] == "aerosol_can"
    assert categories[2] == "air_conditioner"
    assert categories[1203] == "zucchini"
    assert categories[5] != "five"
    thing_classes = get_lvis_instances_meta(name)["thing_classes"]
    assert [categories[i] for i in range(1, 1204)] == list(thing_classes)
    # the category id of an annotation is kept as the file gives it
    assert records[0]["annotations"] == [{"iscrowd": 0, "category_id": 9}]


def test_categories_metadata_follows_the_version_in_the_dataset_name(tmp_path):
    content = {"images": [image(1, "val2017/a.jpg")], "annotations": [], "categories": CATEGORIES}
    path = write_json(tmp_path, content)
    load_lvis_json(path, "coco_", "nz_dp_lvis_v0.5_categories")
    v05 = MetadataCatalog.get("nz_dp_lvis_v0.5_categories").categories
    assert len(v05) == 1230
    assert sorted(v05) == list(range(1, 1231))
    assert (v05[1], v05[2], v05[1230]) == ("acorn", "aerosol_can", "zucchini")
    load_lvis_json(path, "coco_", "nz_dp_lvis_v0.5_cocofied_categories")
    cocofied = MetadataCatalog.get("nz_dp_lvis_v0.5_cocofied_categories").categories
    assert len(cocofied) == 80
    assert sorted(cocofied) == list(range(1, 81))
    assert (cocofied[1], cocofied[2], cocofied[80]) == ("person", "bicycle", "toothbrush")


def test_dataset_name_without_known_lvis_version_is_rejected(tmp_path):
    content = {"images": [image(1, "val2017/a.jpg")], "annotations": [], "categories": CATEGORIES}
    path = write_json(tmp_path, content)
    with pytest.raises(ValueError) as info:
        load_lvis_json(path, "coco_", "nz_dp_lvis_plain")
    assert str(info.value) == "No built-in metadata for dataset nz_dp_lvis_plain"
    # the same file loads under a name that carries a version
    assert len(load_lvis_json(path, "coco_", "nz_dp_lvis_v1_after_plain")) == 1


def test_polygon_segmentation_drops_invalid_polygons(tmp_path):
    valid = [0, 0, 4, 0, 4, 4]
    longer = [0.5, 0.5, 4, 0, 4, 4, 0, 4]
    rle = {"size": [10, 20], "counts": [0, 3, 197]}
    content = {
        "images": [image(1, "val2017/a.jpg")],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 5,
                "segmentation": [[0, 0, 1, 1], valid, [0, 0, 1, 1, 2, 2, 3], longer],
            },
            {"id": 2, "image_id": 1, "category_id": 5, "segmentation": [[0, 0, 1, 1], [1, 2, 3]]},
            {"id": 3, "image_id": 1, "category_id": 5, "segmentation": []},
            {"id": 4, "image_id": 1, "category_id": 5, "segmentation": rle},
        ],
        "categories": CATEGORIES,
    }
    records = load_lvis_json(write_json(tmp_path, content), "coco_", "nz_dp_lvis_v1_polygons")
    assert records[0]["annotations"] == [
        {"iscrowd": 0, "category_id": 5, "segmentation": [valid, longer]},
        # nothing valid remains: no "segmentation" key at all
        {"iscrowd": 0, "category_id": 5},
        {"iscrowd": 0, "category_id": 5},
        # a mask that is not a list of polygons is kept as given
        {"iscrowd": 0, "category_id": 5, "segmentation": rle},
    ]


def test_keypoints_are_shifted_and_densepose_keys_copied(tmp_path):
    iuv = {
        "dp_x": [10.5, 20.0],
        "dp_y": [30.0, 40.25],
        "dp_I": [1.0, 2.0],
        "dp_U": [0.1, 0.2],
        "dp_V": [0.3, 0.4],
        "dp_masks": [{"size": [256, 256], "counts": "abc"}, []],
    }
    cse = {"dp_x": [1.0], "dp_y": [2.0], "dp_vertex": [1234], "ref_model": "smpl_27554"}
    first = {
        "id": 1,
        "image_id": 1,
        "category_id": 5,
        "keypoints": [1, 2, 2, 0, 0, 0, 7, 9, 1],
        "dp_other": [1],
        "area": 3.5,
    }
    first.update(iuv)
    second = {"id": 2, "image_id": 1, "category_id": 9, "keypoints": []}
    second.update(cse)
    content = {
        "images": [image(1, "val2017/a.jpg")],
        "annotations": [first, second],
        "categories": CATEGORIES,
    }
    path = write_json(tmp_path, content)
    records = load_lvis_json(path, "coco_", "nz_dp_lvis_v1_densepose")
    # x and y get + 0.5, the visibility flag (every third value) stays
    expected_first = {
        "iscrowd": 0,
        "category_id": 5,
        "keypoints": [1.5, 2.5, 2, 0.5, 0.5, 0, 7.5, 9.5, 1],
    }
    expected_first.update(iuv)
    expected_second = {"iscrowd": 0, "category_id": 9, "keypoints": []}
    expected_second.update(cse)
    assert records[0]["annotations"] == [expected_first, expected_second]
    # loading the same file again shifts from the file's values, not from the shifted ones
    again = load_lvis_json(path, "coco_", "nz_dp_lvis_v1_densepose")
    assert again == records
    assert again[0]["annotations"][0]["keypoints"] == [1.5, 2.5, 2, 0.5, 0.5, 0, 7.5, 9.5, 1]


def test_duplicate_annotation_ids_are_rejected_whatever_the_file_is_called(tmp_path):
    content = {
        "images": [image(1, "val2017/a.jpg"), image(2, "val2017/b.jpg")],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 5},
            {"id": 1, "image_id": 2, "category_id": 5},
        ],
        "categories": CATEGORIES,
    }
    for file_name in ["train.json", "lvis_minival.json"]:
        path = write_json(tmp_path, content, file_name)
        with pytest.raises(AssertionError) as info:
            load_lvis_json(path, "coco_", "nz_dp_lvis_v1_duplicates")
        assert str(info.value) == "Annotation ids in '{}' are not unique!".format(path)
    # with distinct ids the same data loads
    content["annotations"][1]["id"] = 2
    records = load_lvis_json(
        write_json(tmp_path, content, "train.json"), "coco_", "nz_dp_lvis_v1_duplicates"
    )
    assert [r["annotations"] for r in records] == [
        [{"iscrowd": 0, "category_id": 5}],
        [{"iscrowd": 0, "category_id": 5}],
    ]


def test_missing_annotation_file_raises_os_error(tmp_path):
    missing = str(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        load_lvis_json(missing, "coco_", "nz_dp_lvis_v1_missing")


def test_loading_twice_gives_equal_records_and_does_not_change_the_file(tmp_path):
    content = {
        "images": [image(2, "val2017/b.jpg", neg_category_ids=[1]), image(1, "train2017/a.jpg")],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 5,
                "bbox": [1, 2, 3, 4],
                "segmentation": [[0, 0, 1, 1], [0, 0, 4, 0, 4, 4]],
                "keypoints": [3, 4, 2],
                "dp_x": [1.0],
            }
        ],
        "categories": CATEGORIES,
    }
    original = copy.deepcopy(content)
    path = write_json(tmp_path, content)
    first = load_lvis_json(path, "coco_", "nz_dp_lvis_v1_twice")
    second = load_lvis_json(path, "coco_", "nz_dp_lvis_v1_twice")
    assert first == second
    assert len(first) == 2
    assert first[0]["annotations"] == [
        {
            "bbox": [1, 2, 3, 4],
            "bbox_mode": BoxMode.XYWH_ABS,
            "iscrowd": 0,
            "category_id": 5,
            "segmentation": [[0, 0, 4, 0, 4, 4]],
            "keypoints": [3.5, 4.5, 2],
            "dp_x": [1.0],
        }
    ]
    with open(path, encoding="utf-8") as stream:
        assert json.load(stream) == original
    # the dataset name of the call is what the records carry
    renamed = load_lvis_json(path, "other_", "nz_dp_lvis_v1_twice_renamed")
    assert [r["dataset"] for r in renamed] == ["nz_dp_lvis_v1_twice_renamed"] * 2
    assert [r["file_name"] for r in renamed] == ["other_train2017/a.jpg", "other_val2017/b.jpg"]
    assert [r["dataset"] for r in first] == ["nz_dp_lvis_v1_twice"] * 2


def test_loading_logs_what_was_loaded(tmp_path, caplog):
    content = {
        "images": [image(1, "val2017/a.jpg"), image(2, "val2017/b.jpg")],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 5}],
        "categories": CATEGORIES,
    }
    path = write_json(tmp_path, content)
    with caplog.at_level(logging.INFO):
        records = load_lvis_json(path, "coco_", "nz_dp_lvis_v1_output")
    assert len(records) == 2
    assert "Loaded 2 images in LVIS format from {}".format(path) in caplog.messages
    assert "Dataset nz_dp_lvis_v1_output has 1203 categories" in caplog.messages
