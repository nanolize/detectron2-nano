"""Runs of the program tools/visualize_data.py, each with one input."""

import contextlib
import io
import numpy as np
import os
import runpy
import sys
import cv2

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCRIPT = os.path.join(ROOT, "tools", "visualize_data.py")
BG_BGR = (160, 110, 60)
HEIGHT, WIDTH = 120, 160


def write_image(path, height=HEIGHT, width=WIDTH):
    img = np.empty((height, width, 3), np.uint8)
    img[:] = BG_BGR
    cv2.imwrite(str(path), img)


def record(path, image_id, boxes=(), height=HEIGHT, width=WIDTH):
    return {
        "file_name": str(path),
        "image_id": image_id,
        "height": height,
        "width": width,
        "annotations": [
            {"bbox": list(box), "bbox_mode": BoxMode.XYXY_ABS, "category_id": 0} for box in boxes
        ],
    }


def describe(out_dir, tmp_path):
    """The files of a directory with their sizes and whether anything was drawn on them."""
    if not os.path.isdir(str(out_dir)):
        return None
    shown = []
    for name in sorted(os.listdir(str(out_dir))):
        img = cv2.imread(os.path.join(str(out_dir), name), cv2.IMREAD_COLOR)
        diff = np.abs(img.astype(int) - np.array(BG_BGR, dtype=int)).max(axis=2)
        shown.append([name, list(img.shape), bool((diff > 40).sum() > 50)])
    return shown


def run(tmp_path, argv, datasets, out_dir=None):
    """Run the program; show its exit, the images it announced and the files it wrote."""
    out, err = io.StringIO(), io.StringIO()
    saved_argv = sys.argv
    state = np.random.get_state()
    np.random.seed(0)
    for name, dicts in datasets.items():
        DatasetCatalog.register(name, lambda dicts=dicts: dicts)
        MetadataCatalog.get(name).set(thing_classes=["cat"])
    sys.argv = [SCRIPT] + [str(a) for a in argv]
    result = {"exit": "returned"}
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                runpy.run_path(SCRIPT, run_name="__main__")
            except SystemExit as exc:
                result["exit"] = "SystemExit({!r})".format(exc.code)
                lines = err.getvalue().strip().splitlines()
                result["error"] = lines[-1] if lines else ""
    finally:
        sys.argv = saved_argv
        np.random.set_state(state)
        for name in datasets:
            DatasetCatalog.remove(name)
            MetadataCatalog.remove(name)
    result["saving"] = [
        line.replace(str(tmp_path), "<tmp>")
        for line in out.getvalue().splitlines()
        if line.startswith("Saving to")
    ]
    result["files"] = describe(tmp_path / "out" if out_dir is None else out_dir, tmp_path)
    return result


def scenario_annotation_one_boxed_one_plain_image(tmp_path):
    write_image(tmp_path / "boxed.png")
    write_image(tmp_path / "plain.png")
    dicts = [
        record(tmp_path / "boxed.png", 1, boxes=[(40, 50, 100, 100)]),
        record(tmp_path / "plain.png", 2),
    ]
    argv = ["--source", "annotation", "--output-dir", tmp_path / "out"]
    argv += ["DATASETS.TRAIN", "('nanolize_svd_two',)"]
    return run(tmp_path, argv, {"nanolize_svd_two": dicts})


def scenario_annotation_output_dir_with_trailing_separator(tmp_path):
    write_image(tmp_path / "plain.png")
    dicts = [record(tmp_path / "plain.png", 2)]
    argv = ["--source", "annotation", "--output-dir", str(tmp_path / "out") + os.sep]
    argv += ["DATASETS.TRAIN", "('nanolize_svd_sep',)"]
    return run(tmp_path, argv, {"nanolize_svd_sep": dicts})


def scenario_annotation_same_basename_in_two_datasets(tmp_path):
    os.makedirs(str(tmp_path / "a"))
    os.makedirs(str(tmp_path / "b"))
    write_image(tmp_path / "a" / "same.png")
    write_image(tmp_path / "b" / "same.png", height=60, width=80)
    datasets = {
        "nanolize_svd_same_a": [record(tmp_path / "a" / "same.png", 1)],
        "nanolize_svd_same_b": [record(tmp_path / "b" / "same.png", 2, height=60, width=80)],
    }
    argv = ["--source", "annotation", "--output-dir", tmp_path / "out"]
    argv += ["DATASETS.TRAIN", "('nanolize_svd_same_a', 'nanolize_svd_same_b')"]
    return run(tmp_path, argv, datasets)


def scenario_annotation_equals_form_of_options(tmp_path):
    write_image(tmp_path / "boxed.png")
    dicts = [record(tmp_path / "boxed.png", 1, boxes=[(40, 50, 100, 100)])]
    config = tmp_path / "config.yaml"
    config.write_text('DATASETS:\n  TRAIN: ("nanolize_svd_equals",)\n', encoding="utf-8")
    argv = ["--source=annotation", "--config-file={}".format(config)]
    argv += ["--output-dir={}".format(tmp_path / "out")]
    return run(tmp_path, argv, {"nanolize_svd_equals": dicts})


def scenario_annotation_keypoint_on_with_no_keypoints_anywhere(tmp_path):
    write_image(tmp_path / "boxed.png")
    dicts = [record(tmp_path / "boxed.png", 1, boxes=[(40, 50, 100, 100)])]
    argv = ["--source", "annotation", "--output-dir", tmp_path / "out"]
    argv += ["DATASETS.TRAIN", "('nanolize_svd_nokp',)", "MODEL.KEYPOINT_ON", "True"]
    return run(tmp_path, argv, {"nanolize_svd_nokp": dicts})


def scenario_source_given_twice_last_one_invalid(tmp_path):
    write_image(tmp_path / "plain.png")
    dicts = [record(tmp_path / "plain.png", 2)]
    argv = ["--source", "annotation", "--source", "loader", "--output-dir", tmp_path / "out"]
    argv += ["DATASETS.TRAIN", "('nanolize_svd_twice',)"]
    return run(tmp_path, argv, {"nanolize_svd_twice": dicts})


def scenario_no_arguments_at_all(tmp_path):
    return run(tmp_path, [], {})


def scenario_output_dir_without_a_value(tmp_path):
    return run(tmp_path, ["--source", "annotation", "--output-dir"], {})


def scenario_option_value_missing_for_config_key(tmp_path):
    write_image(tmp_path / "plain.png")
    dicts = [record(tmp_path / "plain.png", 2)]
    argv = ["--source", "annotation", "--output-dir", tmp_path / "out", "DATASETS.TRAIN"]
    return run(tmp_path, argv, {"nanolize_svd_odd": dicts})


def scenario_unknown_config_key_in_options(tmp_path):
    argv = ["--source", "annotation", "--output-dir", tmp_path / "out"]
    argv += ["DATASETS.NO_SUCH_KEY", "1"]
    return run(tmp_path, argv, {})
