"""Inputs for densepose.data.datasets.lvis.load_lvis_json."""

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

from densepose.data.datasets.lvis import load_lvis_json  # noqa: E402
from detectron2.data import MetadataCatalog  # noqa: E402

CATEGORIES = [{"id": 5, "name": "five"}, {"id": 9, "name": "nine"}]
URL = "http://images.cocodataset.org/val2017/a.jpg"


def load(tmp_path, content, dataset_name, file_name="annotations.json", image_root="coco_"):
    path = tmp_path / file_name
    path.write_text(json.dumps(content), encoding="utf-8")
    return load_lvis_json(str(path), image_root, dataset_name)


def one_image(annotations, **extra):
    image = {"id": 1, "coco_url": URL, "height": 10, "width": 20}
    image.update(extra)
    return {"images": [image], "annotations": annotations, "categories": CATEGORIES}


def scenario_no_images_no_annotations_no_categories(tmp_path):
    content = {"images": [], "annotations": [], "categories": []}
    records = load(tmp_path, content, "nz_sc_lvis_v1_empty")
    return [records, len(MetadataCatalog.get("nz_sc_lvis_v1_empty").categories)]


def scenario_image_without_annotations(tmp_path):
    return load(tmp_path, one_image([]), "nz_sc_lvis_v1_a")


def scenario_annotation_with_only_category(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5}
    return load(tmp_path, one_image([annotation]), "nz_sc_lvis_v1_b")


def scenario_annotation_without_category(tmp_path):
    annotation = {"id": 1, "image_id": 1, "bbox": [1, 2, 3, 4]}
    return load(tmp_path, one_image([annotation]), "nz_sc_lvis_v1_c")


def scenario_annotation_with_ignore_flag_set(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "ignore": 1}
    return load(tmp_path, one_image([annotation]), "nz_sc_lvis_v1_d")


def scenario_annotation_with_iscrowd_set(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "iscrowd": 1, "bbox": [1, 2, 3, 4]}
    return load(tmp_path, one_image([annotation]), "nz_sc_lvis_v1_e")


def scenario_polygon_with_exactly_three_points_and_one_with_two(tmp_path):
    polygons = [[0, 0, 1, 1], [0, 0, 1, 0, 1, 1]]
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "segmentation": polygons}
    return load(tmp_path, one_image([annotation]), "nz_sc_lvis_v1_f")


def scenario_keypoints_with_float_and_negative_coordinates(tmp_path):
    keypoints = [1.25, -2, 2, -0.5, 0, 1]
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "keypoints": keypoints}
    return load(tmp_path, one_image([annotation]), "nz_sc_lvis_v1_g")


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
    records = load(tmp_path, one_image([annotation]), "nz_sc_lvis_v1_h")
    return sorted(records[0]["annotations"][0].items())


def scenario_annotation_of_an_image_that_is_not_listed(tmp_path):
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 5},
        {"id": 2, "image_id": 99, "category_id": 9},
    ]
    return load(tmp_path, one_image(annotations), "nz_sc_lvis_v1_i")


def scenario_duplicate_annotation_ids_in_one_image(tmp_path):
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 5},
        {"id": 1, "image_id": 1, "category_id": 9},
    ]
    try:
        return load(tmp_path, one_image(annotations), "nz_sc_lvis_v1_j", "train.json")
    except AssertionError as error:
        return type(error).__name__ + ": " + str(error).replace(str(tmp_path), "<dir>")


def scenario_image_without_coco_url(tmp_path):
    content = {
        "images": [{"id": 1, "file_name": "a.jpg", "height": 10, "width": 20}],
        "annotations": [],
        "categories": CATEGORIES,
    }
    return load(tmp_path, content, "nz_sc_lvis_v1_k")


def scenario_coco_url_without_any_folder(tmp_path):
    return load(tmp_path, one_image([], coco_url="a.jpg"), "nz_sc_lvis_v1_l")


def scenario_coco_url_with_only_folder_and_name(tmp_path):
    return load(tmp_path, one_image([], coco_url="train2017/a.jpg"), "nz_sc_lvis_v1_m")


def scenario_image_with_negative_and_not_exhaustive_categories(tmp_path):
    content = one_image([], neg_category_ids=[7, 2], not_exhaustive_category_ids=[])
    return load(tmp_path, content, "nz_sc_lvis_v1_n")


def scenario_empty_image_root(tmp_path):
    return load(tmp_path, one_image([]), "nz_sc_lvis_v1_o", image_root="")


def scenario_image_root_is_a_directory_with_separator(tmp_path):
    return load(tmp_path, one_image([]), "nz_sc_lvis_v1_p", image_root="datasets/coco/")


def scenario_dataset_name_without_lvis_version(tmp_path):
    return load(tmp_path, one_image([]), "nz_sc_lvis_plain")


def scenario_dataset_name_with_version_v05(tmp_path):
    records = load(tmp_path, one_image([]), "nz_sc_lvis_v0.5_q")
    categories = MetadataCatalog.get("nz_sc_lvis_v0.5_q").categories
    return [records, len(categories), [categories[i] for i in (1, 2, 3, 615, 1229, 1230)]]


def scenario_dataset_name_with_version_v1(tmp_path):
    records = load(tmp_path, one_image([]), "nz_sc_lvis_v1_r")
    categories = MetadataCatalog.get("nz_sc_lvis_v1_r").categories
    return [records, len(categories), [categories[i] for i in (1, 2, 3, 602, 1202, 1203)]]


def scenario_dataset_name_cocofied(tmp_path):
    load(tmp_path, one_image([]), "nz_sc_lvis_v0.5_cocofied_s")
    categories = MetadataCatalog.get("nz_sc_lvis_v0.5_cocofied_s").categories
    return sorted(categories.items())


def scenario_missing_annotation_file(tmp_path):
    try:
        return load_lvis_json(str(tmp_path / "missing.json"), "coco_", "nz_sc_lvis_v1_missing")
    except OSError as error:
        return type(error).__name__


def scenario_same_file_loaded_twice(tmp_path):
    annotation = {"id": 1, "image_id": 1, "category_id": 5, "keypoints": [1, 2, 2]}
    first = load(tmp_path, one_image([annotation]), "nz_sc_lvis_v1_twice")
    second = load(tmp_path, one_image([annotation]), "nz_sc_lvis_v1_twice")
    return [first, second, first == second]
