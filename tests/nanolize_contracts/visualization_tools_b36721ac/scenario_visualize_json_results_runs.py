"""Runs of the program tools/visualize_json_results.py, each with one input."""

import contextlib
import io
import json
import numpy as np
import os
import runpy
import sys
import cv2

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCRIPT = os.path.join(ROOT, "tools", "visualize_json_results.py")
BG_BGR = (160, 110, 60)
HEIGHT, WIDTH = 120, 160
MAPPING = {"thing_dataset_id_to_contiguous_id": {7: 0, 9: 1}}


def write_image(path):
    img = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    img[:] = BG_BGR
    cv2.imwrite(str(path), img)


def record(path, image_id, boxes=()):
    return {
        "file_name": str(path),
        "image_id": image_id,
        "height": HEIGHT,
        "width": WIDTH,
        "annotations": [
            {"bbox": list(box), "bbox_mode": BoxMode.XYXY_ABS, "category_id": 0} for box in boxes
        ],
    }


def describe(out_dir):
    """The files of a directory: size, and whether the left and the right half were drawn on."""
    if not os.path.isdir(str(out_dir)):
        return None
    shown = []
    for name in sorted(os.listdir(str(out_dir))):
        img = cv2.imread(os.path.join(str(out_dir), name), cv2.IMREAD_COLOR)
        diff = np.abs(img.astype(int) - np.array(BG_BGR, dtype=int)).max(axis=2)
        half = img.shape[1] // 2
        left = bool((diff[:, :half] > 40).sum() > 50)
        right = bool((diff[:, half:] > 40).sum() > 50)
        shown.append([name, list(img.shape), left, right])
    return shown


def run(tmp_path, name, dicts, predictions, flags=(), metadata=MAPPING, raw=None):
    """Run the program on one dataset and one results file; show its exit and its files."""
    results = tmp_path / "results.json"
    text = json.dumps(predictions) if raw is None else raw
    results.write_text(text, encoding="utf-8")
    out_dir = tmp_path / "out"
    out, err = io.StringIO(), io.StringIO()
    saved_argv = sys.argv
    state = np.random.get_state()
    np.random.seed(0)
    DatasetCatalog.register(name, lambda: dicts)
    MetadataCatalog.get(name).set(thing_classes=["cat", "dog"], **metadata)
    argv = ["--input", str(results), "--output", str(out_dir), "--dataset", name]
    sys.argv = [SCRIPT] + argv + [str(a) for a in flags]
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
        DatasetCatalog.remove(name)
        MetadataCatalog.remove(name)
    result["files"] = describe(out_dir)
    return result


def one_image(tmp_path, boxes=()):
    write_image(tmp_path / "a.png")
    return [record(tmp_path / "a.png", 1, boxes=boxes)]


def scenario_prediction_and_ground_truth_on_one_image(tmp_path):
    dicts = one_image(tmp_path, boxes=[(100, 60, 150, 110)])
    preds = [{"image_id": 1, "category_id": 9, "bbox": [20, 40, 40, 40], "score": 0.75}]
    return run(tmp_path, "nanolize_svj_both", dicts, preds)


def scenario_score_equal_to_given_threshold(tmp_path):
    dicts = one_image(tmp_path)
    preds = [{"image_id": 1, "category_id": 7, "bbox": [20, 40, 40, 40], "score": 0.25}]
    return run(tmp_path, "nanolize_svj_equal", dicts, preds, flags=["--conf-threshold", "0.25"])


def scenario_threshold_in_equals_form_and_exponent_notation(tmp_path):
    dicts = one_image(tmp_path)
    preds = [{"image_id": 1, "category_id": 7, "bbox": [20, 40, 40, 40], "score": 0.25}]
    return run(tmp_path, "nanolize_svj_exp", dicts, preds, flags=["--conf-threshold=2e-1"])


def scenario_threshold_given_without_a_value(tmp_path):
    dicts = one_image(tmp_path)
    return run(tmp_path, "nanolize_svj_novalue", dicts, [], flags=["--conf-threshold"])


def scenario_unknown_option(tmp_path):
    dicts = one_image(tmp_path)
    return run(tmp_path, "nanolize_svj_unknown", dicts, [], flags=["--show"])


def scenario_results_file_is_not_json(tmp_path):
    dicts = one_image(tmp_path)
    return run(tmp_path, "nanolize_svj_notjson", dicts, [], raw="not json")


def scenario_prediction_without_image_id(tmp_path):
    dicts = one_image(tmp_path)
    preds = [{"category_id": 7, "bbox": [20, 40, 40, 40], "score": 0.75}]
    return run(tmp_path, "nanolize_svj_noimage", dicts, preds)


def scenario_prediction_without_score(tmp_path):
    dicts = one_image(tmp_path)
    preds = [{"image_id": 1, "category_id": 7, "bbox": [20, 40, 40, 40]}]
    return run(tmp_path, "nanolize_svj_noscore", dicts, preds)


def scenario_low_score_prediction_of_unknown_category(tmp_path):
    dicts = one_image(tmp_path)
    preds = [{"image_id": 1, "category_id": 3, "bbox": [20, 40, 40, 40], "score": 0.25}]
    return run(tmp_path, "nanolize_svj_lowunknown", dicts, preds)


def scenario_high_score_prediction_of_unknown_category(tmp_path):
    dicts = one_image(tmp_path)
    preds = [{"image_id": 1, "category_id": 3, "bbox": [20, 40, 40, 40], "score": 0.75}]
    return run(tmp_path, "nanolize_svj_highunknown", dicts, preds)


def scenario_dataset_named_lvis_without_mapping(tmp_path):
    dicts = one_image(tmp_path)
    preds = [{"image_id": 1, "category_id": 2, "bbox": [20, 40, 40, 40], "score": 0.75}]
    return run(tmp_path, "nanolize_svj_lvis_named", dicts, preds, metadata={})


def scenario_dataset_without_mapping_and_empty_results(tmp_path):
    dicts = one_image(tmp_path)
    return run(tmp_path, "nanolize_svj_nomapping", dicts, [], metadata={})
