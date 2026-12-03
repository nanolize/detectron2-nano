"""Inputs for the program datasets/prepare_cocofied_lvis.py, run in a fresh working directory."""
import json
import os
import runpy
import sys
from pathlib import Path

PROGRAM = Path(__file__).resolve().parents[3] / "datasets" / "prepare_cocofied_lvis.py"
VARIABLE = "DETECTRON2_DATASETS"


def run_in(tmp_path, train=None, val=None, runs=1):
    """Write the two LVIS files below tmp_path/datasets/lvis, run the program there, give its files."""
    directory = tmp_path / "datasets" / "lvis"
    directory.mkdir(parents=True, exist_ok=True)
    empty = {"images": [], "categories": [], "annotations": []}
    for name, obj in (("lvis_v0.5_train.json", train), ("lvis_v0.5_val.json", val)):
        with open(str(directory / name), "w", encoding="utf-8") as f:
            json.dump(empty if obj is None else obj, f)
    saved_argv = sys.argv
    saved_cwd = os.getcwd()
    saved_env = os.environ.pop(VARIABLE, None)
    sys.argv = [str(PROGRAM)]
    os.chdir(str(tmp_path))
    try:
        for i in range(runs):
            runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        os.chdir(saved_cwd)
        sys.argv = saved_argv
        if saved_env is not None:
            os.environ.update({VARIABLE: saved_env})
    result = {}
    for path in sorted(directory.iterdir()):
        if path.name.endswith("_cocofied.json"):
            with open(str(path), "r", encoding="utf-8", newline="") as f:
                result[path.name] = f.read()
    return result


def image(image_id, not_exhaustive=(), neg=()):
    return {
        "id": image_id,
        "not_exhaustive_category_ids": list(not_exhaustive),
        "neg_category_ids": list(neg),
    }


def scenario_small_dataset_text_of_both_output_files(tmp_path):
    train = {
        "info": {"year": 2019},
        "images": [image(1, not_exhaustive=[2], neg=[3, 1])],
        "categories": [
            {"id": 1, "synset": "abacus.n.01", "name": "abacus"},
            {"id": 2, "synset": "bus.n.01", "name": "bus_(vehicle)"},
            {"id": 3, "synset": "car.n.01", "name": "car_(automobile)"},
        ],
        "annotations": [
            {"id": 11, "image_id": 1, "category_id": 3, "bbox": [0.5, 1.0, 2.0, 3.25]},
            {"id": 12, "image_id": 1, "category_id": 1, "bbox": [0.0, 0.0, 1.0, 1.0]},
        ],
    }
    return run_in(tmp_path, train=train)


def scenario_empty_dataset(tmp_path):
    return run_in(tmp_path)


def scenario_non_ascii_name_and_extra_top_level_keys(tmp_path):
    val = {
        "licenses": [],
        "images": [image(5)],
        "note": "café",
        "categories": [{"id": 4, "synset": "cup.n.01", "name": "tassé", "def": None}],
        "annotations": [{"id": 1, "image_id": 5, "category_id": 4, "iscrowd": False}],
        "extra": {"k": [1, 2.5, True]},
    }
    return run_in(tmp_path, val=val)


def scenario_two_lvis_categories_with_one_coco_synset(tmp_path):
    train = {
        "images": [image(1)],
        "categories": [
            {"id": 1, "synset": "dog.n.01", "name": "dog"},
            {"id": 2, "synset": "dog.n.01", "name": "hound"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 2},
            {"id": 2, "image_id": 1, "category_id": 1},
        ],
    }
    return run_in(tmp_path, train=train)


def scenario_repeated_ids_in_image_category_lists(tmp_path):
    train = {
        "images": [image(1, not_exhaustive=[7, 7, 8], neg=[8, 9, 8])],
        "categories": [
            {"id": 7, "synset": "fork.n.01", "name": "fork"},
            {"id": 8, "synset": "knife.n.01", "name": "knife"},
            {"id": 9, "synset": "ladle.n.01", "name": "ladle"},
        ],
        "annotations": [],
    }
    return run_in(tmp_path, train=train)


def scenario_annotation_id_missing_in_input(tmp_path):
    train = {
        "images": [image(1)],
        "categories": [{"id": 1, "synset": "vase.n.01", "name": "vase"}],
        "annotations": [{"image_id": 1, "category_id": 1}, {"image_id": 1, "category_id": 1}],
    }
    return run_in(tmp_path, train=train)


def scenario_image_without_not_exhaustive_category_ids(tmp_path):
    train = {
        "images": [{"id": 1, "neg_category_ids": []}],
        "categories": [],
        "annotations": [],
    }
    return run_in(tmp_path, train=train)


def scenario_image_without_neg_category_ids(tmp_path):
    train = {
        "images": [{"id": 1, "not_exhaustive_category_ids": []}],
        "categories": [],
        "annotations": [],
    }
    return run_in(tmp_path, train=train)


def scenario_image_list_names_unknown_category(tmp_path):
    val = {
        "images": [image(1, neg=[99])],
        "categories": [{"id": 1, "synset": "vase.n.01", "name": "vase"}],
        "annotations": [],
    }
    return run_in(tmp_path, val=val)


def scenario_category_without_synset(tmp_path):
    train = {"images": [], "categories": [{"id": 1, "name": "vase"}], "annotations": []}
    return run_in(tmp_path, train=train)


def scenario_input_without_annotations_key(tmp_path):
    return run_in(tmp_path, train={"images": [], "categories": []})


def scenario_input_without_categories_key(tmp_path):
    return run_in(tmp_path, train={"images": [], "annotations": []})


def scenario_input_without_images_key(tmp_path):
    return run_in(tmp_path, train={"categories": [], "annotations": []})


def scenario_annotation_without_category_id(tmp_path):
    train = {
        "images": [image(1)],
        "categories": [{"id": 1, "synset": "vase.n.01", "name": "vase"}],
        "annotations": [{"id": 1, "image_id": 1}],
    }
    return run_in(tmp_path, train=train)


def scenario_program_run_twice(tmp_path):
    val = {
        "images": [image(2, neg=[1])],
        "categories": [{"id": 1, "synset": "bed.n.01", "name": "bed"}],
        "annotations": [],
    }
    return run_in(tmp_path, val=val, runs=2)
