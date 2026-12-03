"""Inputs for densepose.data.datasets.coco.load_coco_json."""

import json
import os
import sys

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

CATEGORIES = [{"id": 5, "name": "person"}, {"id": 9, "name": "dog"}]


def image(image_id, file_name, **extra):
    data = {"id": image_id, "file_name": file_name, "height": 10, "width": 20}
    data.update(extra)
    return data


def load(tmp_path, content, dataset_name, file_name="annotations.json", image_root="imgs"):
    path = tmp_path / file_name
    path.write_text(json.dumps(content), encoding="utf-8")
    return load_coco_json(str(path), image_root, dataset_name)


def one_image(annotations):
    return {"images": [image(1, "a.jpg")], "annotations": annotations, "categories": CATEGORIES}


def message_without_directory(tmp_path, error):
    return type(error).__name__ + ": " + str(error).replace(str(tmp_path), "<dir>")


def scenario_no_images_no_annotations_no_categories(tmp_path):
    content = {"images": [], "annotations": [], "categories": []}
    records = load(tmp_path, content, "nz_sc_coco_empty")
    return [records, MetadataCatalog.get("nz_sc_coco_empty").categories]


def scenario_image_without_annotations(tmp_path):
    return load(tmp_path, one_image([]), "nz_sc_coco_no_annotations")


def scenario_annotation_with_only_category(tmp_path):
    return load(tmp_path, one_image([{"id": 1, "image_id": 1, "category_id": 5}]), "nz_sc_coco_a")


def scenario_annotation_with_bbox_of_floats(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "bbox": [0.25, 1.5, 3.75, 4.0]}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_b")


def scenario_annotation_with_empty_bbox_list(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "bbox": []}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_c")


def scenario_polygon_with_exactly_three_points(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "segmentation": [[0, 0, 1, 0, 1, 1]]}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_d")


def scenario_polygon_with_five_and_seven_coordinates(tmp_path):
    polygons = [[0, 0, 1, 0, 1], [0, 0, 1, 0, 1, 1, 2]]
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "segmentation": polygons}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_e")


def scenario_polygon_with_two_points_only(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "segmentation": [[0, 0, 1, 1]]}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_f")


def scenario_segmentation_empty_list(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "segmentation": []}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_g")


def scenario_segmentation_compressed_rle_dict(tmp_path):
    rle = {"size": [10, 20], "counts": "abc"}
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "iscrowd": 1, "segmentation": rle}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_h")


def scenario_keypoints_with_float_and_negative_coordinates(tmp_path):
    keypoints = [1.25, -2, 2, -0.5, 0, 1]
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "keypoints": keypoints}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_i")


def scenario_keypoints_with_incomplete_triple(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "keypoints": [1, 2, 2, 3]}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_j")


def scenario_all_densepose_keys_in_one_annotation(tmp_path):
    annotation = {
        "id": 1,
        "image_id": 1,
        "category_id": 5,
        "dp_x": [1.0],
        "dp_y": [2.0],
        "dp_I": [3.0],
        "dp_U": [0.5],
        "dp_V": [0.25],
        "dp_vertex": [7],
        "ref_model": "smpl_27554",
        "dp_masks": [[]],
        "dp_unknown": [1],
    }
    records = load(tmp_path, one_image([annotation]), "nz_sc_coco_k")
    return sorted(records[0]["annotations"][0].items())


def scenario_annotation_with_ignore_flag_set(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "ignore": 1}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_l")


def scenario_annotation_with_ignore_flag_zero(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "ignore": 0}
    return load(tmp_path, one_image([annotation]), "nz_sc_coco_m")


def scenario_annotation_of_an_image_that_is_not_listed(tmp_path):
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 5},
        {"id": 2, "image_id": 99, "category_id": 9},
    ]
    return load(tmp_path, one_image(annotations), "nz_sc_coco_n")


def scenario_annotation_category_not_among_categories(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 77}
    records = load(tmp_path, one_image([annotation]), "nz_sc_coco_o")
    return [records, MetadataCatalog.get("nz_sc_coco_o").categories]


def scenario_duplicate_annotation_ids_in_one_image(tmp_path):
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 5},
        {"id": 1, "image_id": 1, "category_id": 9},
    ]
    try:
        return load(tmp_path, one_image(annotations), "nz_sc_coco_p", "train.json")
    except AssertionError as error:
        return message_without_directory(tmp_path, error)


def scenario_duplicate_annotation_ids_in_minival_file(tmp_path):
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 5},
        {"id": 1, "image_id": 1, "category_id": 9},
    ]
    return load(tmp_path, one_image(annotations), "nz_sc_coco_q", "minival.json")


def scenario_duplicate_annotation_ids_in_directory_named_minival(tmp_path):
    directory = tmp_path / "minival"
    directory.mkdir()
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 5},
        {"id": 1, "image_id": 1, "category_id": 9},
    ]
    return load(directory, one_image(annotations), "nz_sc_coco_r", "train.json")


def scenario_frames_of_two_videos(tmp_path):
    content = {
        "images": [
            image(3, "v2/0.jpg", frame_id=0, vid_id="two"),
            image(1, "v1/0.jpg", frame_id=0, vid_id="one"),
            image(2, "v1/1.jpg", frame_id=1, vid_id="one"),
        ],
        "annotations": [],
        "categories": CATEGORIES,
    }
    records = load(tmp_path, content, "nz_sc_coco_s")
    mapping = MetadataCatalog.get("nz_sc_coco_s").video_frame_mapping
    return [records, sorted((video, sorted(frames.items())) for video, frames in mapping.items())]


def scenario_frame_without_video_id(tmp_path):
    content = {
        "images": [image(1, "a.jpg", frame_id=4)],
        "annotations": [],
        "categories": CATEGORIES,
    }
    records = load(tmp_path, content, "nz_sc_coco_t")
    mapping = MetadataCatalog.get("nz_sc_coco_t").video_frame_mapping
    return [records, sorted(mapping.items())]


def scenario_video_id_without_frame_id(tmp_path):
    content = {
        "images": [image(1, "a.jpg", vid_id=4)],
        "annotations": [],
        "categories": CATEGORIES,
    }
    records = load(tmp_path, content, "nz_sc_coco_u")
    return [records, MetadataCatalog.get("nz_sc_coco_u").get("video_frame_mapping", "absent")]


def scenario_same_frame_of_a_video_in_two_images(tmp_path):
    content = {
        "images": [
            image(1, "first.jpg", frame_id=0, vid_id=7),
            image(2, "second.jpg", frame_id=0, vid_id=7),
        ],
        "annotations": [],
        "categories": CATEGORIES,
    }
    load(tmp_path, content, "nz_sc_coco_v")
    mapping = MetadataCatalog.get("nz_sc_coco_v").video_frame_mapping
    return sorted((video, sorted(frames.items())) for video, frames in mapping.items())


def scenario_image_without_file_name(tmp_path):
    content = {
        "images": [{"id": 1, "height": 10, "width": 20}],
        "annotations": [],
        "categories": CATEGORIES,
    }
    return load(tmp_path, content, "nz_sc_coco_w")


def scenario_image_without_height(tmp_path):
    content = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 20}],
        "annotations": [],
        "categories": CATEGORIES,
    }
    return load(tmp_path, content, "nz_sc_coco_x")


def scenario_empty_image_root(tmp_path):
    return load(tmp_path, one_image([]), "nz_sc_coco_y", image_root="")


def scenario_image_root_with_trailing_separator(tmp_path):
    return load(tmp_path, one_image([]), "nz_sc_coco_z", image_root="imgs/")


def scenario_missing_annotation_file(tmp_path):
    try:
        return load_coco_json(str(tmp_path / "missing.json"), "imgs", "nz_sc_coco_missing")
    except OSError as error:
        return type(error).__name__


def scenario_same_file_loaded_twice(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "keypoints": [1, 2, 2]}
    first = load(tmp_path, one_image([annotation]), "nz_sc_coco_twice")
    second = load(tmp_path, one_image([annotation]), "nz_sc_coco_twice")
    return [first, second, first == second]


def scenario_image_ids_out_of_order_with_annotations(tmp_path):
    content = {
        "images": [image(20, "t.jpg"), image(3, "c.jpg"), image(100, "h.jpg")],
        "annotations": [
            {"id": 9, "image_id": 100, "category_id": 5},
            {"id": 4, "image_id": 3, "category_id": 9},
            {"id": 2, "image_id": 100, "category_id": 9},
        ],
        "categories": CATEGORIES,
    }
    return load(tmp_path, content, "nz_sc_coco_sorted")
