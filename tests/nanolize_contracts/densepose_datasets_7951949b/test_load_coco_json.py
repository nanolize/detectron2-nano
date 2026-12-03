"""densepose.data.datasets.coco.load_coco_json on tiny annotation files."""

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

from densepose.data.datasets.coco import load_coco_json  # noqa: E402
from detectron2.data import MetadataCatalog  # noqa: E402
from detectron2.structures import BoxMode  # noqa: E402

CATEGORIES = [{"id": 5, "name": "person"}, {"id": 9, "name": "dog"}]


def image(image_id, file_name, height=10, width=20, **extra):
    data = {"id": image_id, "file_name": file_name, "height": height, "width": width}
    data.update(extra)
    return data


def write_json(tmp_path, content, name="annotations.json"):
    path = tmp_path / name
    path.write_text(json.dumps(content), encoding="utf-8")
    return str(path)


def test_images_and_annotations_are_combined_into_records(tmp_path):
    content = {
        "images": [image(7, "b.jpg", 4, 6), image(3, "a.jpg")],
        "annotations": [
            {"id": 11, "image_id": 3, "category_id": 5, "iscrowd": 0, "bbox": [1, 2, 3, 4]},
            {"id": 12, "image_id": 7, "category_id": 9, "iscrowd": 1, "bbox": [0.5, 0, 2, 2.5]},
            {"id": 13, "image_id": 3, "category_id": 9, "iscrowd": 0, "bbox": [5, 5, 1, 1]},
        ],
        "categories": CATEGORIES,
    }
    records = load_coco_json(write_json(tmp_path, content), "imgs", "nz_dp_coco_basic")
    assert records == [
        {
            "file_name": "imgs/a.jpg",
            "height": 10,
            "width": 20,
            "image_id": 3,
            "dataset": "nz_dp_coco_basic",
            "annotations": [
                {
                    "iscrowd": 0,
                    "category_id": 5,
                    "bbox": [1, 2, 3, 4],
                    "bbox_mode": BoxMode.XYWH_ABS,
                },
                {
                    "iscrowd": 0,
                    "category_id": 9,
                    "bbox": [5, 5, 1, 1],
                    "bbox_mode": BoxMode.XYWH_ABS,
                },
            ],
        },
        {
            "file_name": "imgs/b.jpg",
            "height": 4,
            "width": 6,
            "image_id": 7,
            "dataset": "nz_dp_coco_basic",
            "annotations": [
                {
                    "iscrowd": 1,
                    "category_id": 9,
                    "bbox": [0.5, 0, 2, 2.5],
                    "bbox_mode": BoxMode.XYWH_ABS,
                }
            ],
        },
    ]


def test_records_are_ordered_by_image_id(tmp_path):
    content = {
        "images": [image(30, "c.jpg"), image(2, "a.jpg"), image(100, "d.jpg"), image(11, "b.jpg")],
        "annotations": [],
        "categories": CATEGORIES,
    }
    records = load_coco_json(write_json(tmp_path, content), "root", "nz_dp_coco_order")
    assert [r["image_id"] for r in records] == [2, 11, 30, 100]
    assert [r["file_name"] for r in records] == [
        "root/a.jpg",
        "root/b.jpg",
        "root/c.jpg",
        "root/d.jpg",
    ]
    assert [r["annotations"] for r in records] == [[], [], [], []]


def test_no_images_gives_empty_list(tmp_path):
    content = {"images": [], "annotations": [], "categories": []}
    records = load_coco_json(write_json(tmp_path, content), "root", "nz_dp_coco_empty")
    assert records == []
    assert MetadataCatalog.get("nz_dp_coco_empty").categories == {}


def test_image_root_is_joined_with_file_name(tmp_path):
    content = {
        "images": [image(1, "sub/a.jpg"), image(2, "/abs/b.jpg")],
        "annotations": [],
        "categories": CATEGORIES,
    }
    path = write_json(tmp_path, content)
    with_root = load_coco_json(path, "datasets/coco/train2014", "nz_dp_coco_root")
    assert [r["file_name"] for r in with_root] == [
        "datasets/coco/train2014/sub/a.jpg",
        "/abs/b.jpg",
    ]
    with_slash = load_coco_json(path, "root/", "nz_dp_coco_root")
    assert [r["file_name"] for r in with_slash] == ["root/sub/a.jpg", "/abs/b.jpg"]
    no_root = load_coco_json(path, "", "nz_dp_coco_root")
    assert [r["file_name"] for r in no_root] == ["sub/a.jpg", "/abs/b.jpg"]


def test_categories_metadata_maps_id_to_name(tmp_path):
    content = {
        "images": [image(1, "a.jpg")],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 9, "bbox": [0, 0, 1, 1]}],
        "categories": [
            {"id": 9, "name": "dog", "supercategory": "animal"},
            {"id": 5, "name": "person"},
            {"id": 1000, "name": "unused"},
        ],
    }
    records = load_coco_json(write_json(tmp_path, content), "imgs", "nz_dp_coco_categories")
    assert MetadataCatalog.get("nz_dp_coco_categories").categories == {
        5: "person",
        9: "dog",
        1000: "unused",
    }
    # the category id of an annotation is kept as the file gives it, not mapped to a contiguous id
    assert records[0]["annotations"] == [
        {"category_id": 9, "bbox": [0, 0, 1, 1], "bbox_mode": BoxMode.XYWH_ABS}
    ]


def test_annotation_keeps_only_known_keys(tmp_path):
    content = {
        "images": [image(1, "a.jpg", license=4, date_captured="2013-11-17 05:57:24")],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 5,
                "iscrowd": 0,
                "area": 12.5,
                "num_keypoints": 0,
                "custom": "x",
            },
            {"id": 2, "image_id": 1, "category_id": 9, "score": 0.5},
        ],
        "categories": CATEGORIES,
    }
    records = load_coco_json(write_json(tmp_path, content), "imgs", "nz_dp_coco_keys")
    assert records == [
        {
            "file_name": "imgs/a.jpg",
            "height": 10,
            "width": 20,
            "image_id": 1,
            "dataset": "nz_dp_coco_keys",
            # no bbox: neither "bbox" nor "bbox_mode"; no iscrowd in the file: none in the record
            "annotations": [{"iscrowd": 0, "category_id": 5}, {"category_id": 9}],
        }
    ]


def test_polygon_segmentation_drops_invalid_polygons(tmp_path):
    valid = [0, 0, 4, 0, 4, 4]
    longer = [0.5, 0.5, 4, 0, 4, 4, 0, 4]
    content = {
        "images": [image(1, "a.jpg")],
        "annotations": [
            # two points, an odd number of coordinates, and two valid polygons
            {
                "id": 1,
                "image_id": 1,
                "category_id": 5,
                "segmentation": [[0, 0, 1, 1], valid, [0, 0, 1, 1, 2, 2, 3], longer],
            },
            # nothing valid remains: no "segmentation" key at all
            {"id": 2, "image_id": 1, "category_id": 5, "segmentation": [[0, 0, 1, 1], [1, 2, 3]]},
            {"id": 3, "image_id": 1, "category_id": 5, "segmentation": []},
        ],
        "categories": CATEGORIES,
    }
    records = load_coco_json(write_json(tmp_path, content), "imgs", "nz_dp_coco_polygons")
    assert records[0]["annotations"] == [
        {"category_id": 5, "segmentation": [valid, longer]},
        {"category_id": 5},
        {"category_id": 5},
    ]


def test_rle_segmentation_is_kept_as_given(tmp_path):
    rle = {"size": [10, 20], "counts": [0, 3, 197]}
    content = {
        "images": [image(1, "a.jpg")],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 5, "iscrowd": 1, "segmentation": rle}
        ],
        "categories": CATEGORIES,
    }
    records = load_coco_json(write_json(tmp_path, content), "imgs", "nz_dp_coco_rle")
    assert records[0]["annotations"] == [{"iscrowd": 1, "category_id": 5, "segmentation": rle}]


def test_keypoint_coordinates_are_shifted_by_half_a_pixel(tmp_path):
    content = {
        "images": [image(1, "a.jpg")],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 5, "keypoints": [1, 2, 2, 0, 0, 0, 7, 9, 1]},
            {"id": 2, "image_id": 1, "category_id": 5, "keypoints": []},
        ],
        "categories": CATEGORIES,
    }
    path = write_json(tmp_path, content)
    records = load_coco_json(path, "imgs", "nz_dp_coco_keypoints")
    # x and y get + 0.5, the visibility flag (every third value) stays
    assert records[0]["annotations"] == [
        {"category_id": 5, "keypoints": [1.5, 2.5, 2, 0.5, 0.5, 0, 7.5, 9.5, 1]},
        {"category_id": 5, "keypoints": []},
    ]
    # loading the same file again shifts from the file's values, not from the shifted ones
    again = load_coco_json(path, "imgs", "nz_dp_coco_keypoints")
    assert again == records
    assert again[0]["annotations"][0]["keypoints"] == [1.5, 2.5, 2, 0.5, 0.5, 0, 7.5, 9.5, 1]


def test_densepose_keys_are_copied(tmp_path):
    iuv = {
        "dp_x": [10.5, 20.0],
        "dp_y": [30.0, 40.25],
        "dp_I": [1.0, 2.0],
        "dp_U": [0.1, 0.2],
        "dp_V": [0.3, 0.4],
        "dp_masks": [{"size": [256, 256], "counts": "abc"}, []],
    }
    cse = {"dp_x": [1.0], "dp_y": [2.0], "dp_vertex": [1234], "ref_model": "smpl_27554"}
    first = {"id": 1, "image_id": 1, "category_id": 5, "dp_other": [1], "dp_i": [3]}
    first.update(iuv)
    second = {"id": 2, "image_id": 1, "category_id": 5}
    second.update(cse)
    content = {
        "images": [image(1, "a.jpg")],
        "annotations": [first, second],
        "categories": CATEGORIES,
    }
    records = load_coco_json(write_json(tmp_path, content), "imgs", "nz_dp_coco_densepose")
    expected_first = {"category_id": 5}
    expected_first.update(iuv)
    expected_second = {"category_id": 5}
    expected_second.update(cse)
    assert records[0]["annotations"] == [expected_first, expected_second]


def test_video_frames_are_recorded_and_mapped(tmp_path):
    content = {
        "images": [
            image(4, "v2/f0.jpg", frame_id=0, vid_id=2),
            image(1, "v1/f0.jpg", frame_id=0, vid_id=1),
            image(2, "v1/f7.jpg", frame_id=7, vid_id=1),
            image(3, "still.jpg"),
            image(5, "loose.jpg", frame_id=3),
        ],
        "annotations": [],
        "categories": CATEGORIES,
    }
    records = load_coco_json(write_json(tmp_path, content), "frames", "nz_dp_coco_video")
    seen = [
        (r["image_id"], r.get("frame_id", "absent"), r.get("video_id", "absent")) for r in records
    ]
    assert seen == [
        (1, 0, 1),
        (2, 7, 1),
        (3, "absent", "absent"),
        (4, 0, 2),
        (5, 3, None),
    ]
    mapping = MetadataCatalog.get("nz_dp_coco_video").video_frame_mapping
    # a frame without a video id is in no video's mapping
    assert {video: dict(frames) for video, frames in mapping.items()} == {
        1: {0: "frames/v1/f0.jpg", 7: "frames/v1/f7.jpg"},
        2: {0: "frames/v2/f0.jpg"},
    }


def test_dataset_without_frames_gets_no_video_frame_mapping(tmp_path):
    content = {"images": [image(1, "a.jpg")], "annotations": [], "categories": CATEGORIES}
    load_coco_json(write_json(tmp_path, content), "imgs", "nz_dp_coco_no_video")
    metadata = MetadataCatalog.get("nz_dp_coco_no_video")
    assert metadata.get("video_frame_mapping", "absent") == "absent"
    assert metadata.get("categories") == {5: "person", 9: "dog"}


def test_duplicate_annotation_ids_are_rejected(tmp_path):
    content = {
        "images": [image(1, "a.jpg"), image(2, "b.jpg")],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 5},
            {"id": 1, "image_id": 2, "category_id": 5},
        ],
        "categories": CATEGORIES,
    }
    path = write_json(tmp_path, content, "train.json")
    with pytest.raises(AssertionError) as info:
        load_coco_json(path, "imgs", "nz_dp_coco_duplicates")
    assert str(info.value) == "Annotation ids in '{}' are not unique!".format(path)


def test_duplicate_annotation_ids_pass_for_minival_files(tmp_path):
    content = {
        "images": [image(1, "a.jpg"), image(2, "b.jpg")],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 5},
            {"id": 1, "image_id": 2, "category_id": 9},
        ],
        "categories": CATEGORIES,
    }
    # annotation files named after minival / valminusminival are exempt from the check
    for name in ["densepose_minival2014.json", "densepose_valminusminival2014.json"]:
        records = load_coco_json(
            write_json(tmp_path, content, name), "imgs", "nz_dp_coco_minival_duplicates"
        )
        assert [r["annotations"] for r in records] == [[{"category_id": 5}], [{"category_id": 9}]]


def test_ignored_annotation_is_rejected(tmp_path):
    content = {
        "images": [image(1, "a.jpg")],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 5, "ignore": 1}],
        "categories": CATEGORIES,
    }
    with pytest.raises(AssertionError):
        load_coco_json(write_json(tmp_path, content), "imgs", "nz_dp_coco_ignore")
    # ignore == 0 is the same as no ignore flag
    content["annotations"][0]["ignore"] = 0
    records = load_coco_json(write_json(tmp_path, content), "imgs", "nz_dp_coco_ignore")
    assert records[0]["annotations"] == [{"category_id": 5}]


def test_missing_annotation_file_raises_os_error(tmp_path):
    missing = str(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        load_coco_json(missing, "imgs", "nz_dp_coco_missing")


def test_loading_twice_gives_equal_records_and_does_not_change_the_file(tmp_path):
    content = {
        "images": [image(2, "b.jpg", frame_id=1, vid_id=3), image(1, "a.jpg")],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 5,
                "iscrowd": 0,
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
    first = load_coco_json(path, "imgs", "nz_dp_coco_twice")
    second = load_coco_json(path, "imgs", "nz_dp_coco_twice")
    assert first == second
    assert len(first) == 2
    assert first[0]["annotations"] == [
        {
            "iscrowd": 0,
            "category_id": 5,
            "bbox": [1, 2, 3, 4],
            "bbox_mode": BoxMode.XYWH_ABS,
            "segmentation": [[0, 0, 4, 0, 4, 4]],
            "keypoints": [3.5, 4.5, 2],
            "dp_x": [1.0],
        }
    ]
    with open(path, encoding="utf-8") as stream:
        assert json.load(stream) == original
    # the dataset name of the call is what the records carry
    renamed = load_coco_json(path, "other", "nz_dp_coco_twice_renamed")
    assert [r["dataset"] for r in renamed] == ["nz_dp_coco_twice_renamed"] * 2
    assert [r["file_name"] for r in renamed] == ["other/a.jpg", "other/b.jpg"]
    assert [r["dataset"] for r in first] == ["nz_dp_coco_twice"] * 2


def test_loading_prints_nothing_and_logs_what_was_loaded(tmp_path, capsys, caplog):
    content = {
        "images": [image(1, "a.jpg"), image(2, "b.jpg")],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 5}],
        "categories": CATEGORIES,
    }
    path = write_json(tmp_path, content)
    with caplog.at_level(logging.INFO):
        records = load_coco_json(path, "imgs", "nz_dp_coco_output")
    assert len(records) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Loaded 2 images in COCO format from {}".format(path) in caplog.messages
    assert "Dataset nz_dp_coco_output categories: {5: 'person', 9: 'dog'}" in caplog.messages
