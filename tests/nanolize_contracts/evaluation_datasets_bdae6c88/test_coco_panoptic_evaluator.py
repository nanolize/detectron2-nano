import json
import logging
import os
import runpy
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from detectron2.data import MetadataCatalog
from detectron2.evaluation import COCOPanopticEvaluator, DatasetEvaluator
from detectron2.utils.logger import setup_logger

# dataset category ids: 7 is a thing, 21 and 30 are stuff
CATEGORIES = [
    {"id": 7, "name": "person", "isthing": 1, "supercategory": "x"},
    {"id": 21, "name": "grass", "isthing": 0, "supercategory": "x"},
    {"id": 30, "name": "sky", "isthing": 0, "supercategory": "x"},
]
# ground truth segment ids of the one 4x4 image
GT_IDS = [
    [1, 1, 2, 2],
    [1, 1, 2, 2],
    [3, 3, 3, 3],
    [4, 4, 4, 4],
]
GT_SEGMENTS = [
    {"id": 1, "category_id": 7, "area": 4, "bbox": [0, 0, 2, 2], "iscrowd": 0},
    {"id": 2, "category_id": 7, "area": 4, "bbox": [2, 0, 2, 2], "iscrowd": 0},
    {"id": 3, "category_id": 21, "area": 4, "bbox": [0, 2, 4, 1], "iscrowd": 0},
    {"id": 4, "category_id": 30, "area": 4, "bbox": [0, 3, 4, 1], "iscrowd": 0},
]


def write_png(path, ids):
    ids = np.array(ids, dtype=np.uint32)
    rgb = np.stack([ids % 256, ids // 256 % 256, ids // 65536 % 256], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(str(path))


def write_ground_truth(root):
    gt_dir = root / "gt_png"
    gt_dir.mkdir(parents=True)
    write_png(gt_dir / "a.png", GT_IDS)
    gt_json = root / "gt.json"
    data = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 4, "height": 4}],
        "annotations": [{"image_id": 1, "file_name": "a.png", "segments_info": GT_SEGMENTS}],
        "categories": CATEGORIES,
    }
    gt_json.write_text(json.dumps(data), encoding="utf-8")
    return gt_json, gt_dir


@pytest.fixture
def dataset(tmp_path, request):
    gt_json, gt_dir = write_ground_truth(tmp_path / "data")
    name = "nanolize_panoptic_{}".format(request.node.name)
    MetadataCatalog.get(name).set(
        panoptic_json=str(gt_json),
        panoptic_root=str(gt_dir),
        thing_dataset_id_to_contiguous_id={7: 0},
        stuff_dataset_id_to_contiguous_id={21: 1, 30: 2},
        label_divisor=1000,
    )
    yield name
    MetadataCatalog.remove(name)


INPUT = {"image_id": 1, "file_name": "/some/where/a.jpg"}

PERFECT_SEGMENTS = [
    {"id": 1, "category_id": 0, "isthing": True},
    {"id": 2, "category_id": 0, "isthing": True},
    {"id": 3, "category_id": 1, "isthing": False},
    {"id": 4, "category_id": 2, "isthing": False},
]

# the second person is missed (left void), half of the sky is predicted as grass
PARTIAL_IDS = [
    [1, 1, 0, 0],
    [1, 1, 0, 0],
    [3, 3, 3, 3],
    [4, 4, 3, 3],
]
PARTIAL_SEGMENTS = [
    {"id": 1, "category_id": 0, "isthing": True},
    {"id": 3, "category_id": 1, "isthing": False},
    {"id": 4, "category_id": 2, "isthing": False},
]


def segments(infos):
    return [dict(s) for s in infos]


def assert_scores(res, expected):
    assert list(res.keys()) == list(ALL_100.keys())
    assert list(expected.keys()) == list(ALL_100.keys())
    for key, value in expected.items():
        assert res[key] == pytest.approx(value, abs=1e-9), key


ALL_100 = {
    "PQ": 100.0,
    "SQ": 100.0,
    "RQ": 100.0,
    "PQ_th": 100.0,
    "SQ_th": 100.0,
    "RQ_th": 100.0,
    "PQ_st": 100.0,
    "SQ_st": 100.0,
    "RQ_st": 100.0,
}


# person: one of two found; grass: overlap 4 / 6; sky: overlap 2 / 4 is no match
PARTIAL_EXPECTED = {
    "PQ": 100 * 4 / 9,
    "SQ": 100 * 5 / 9,
    "RQ": 100 * 5 / 9,
    "PQ_th": 100 * 2 / 3,
    "SQ_th": 100.0,
    "RQ_th": 100 * 2 / 3,
    "PQ_st": 100 / 3,
    "SQ_st": 100 / 3,
    "RQ_st": 50.0,
}
# both persons and the grass found, the sky (overlap 2 / 4) not
NONE_EXPECTED = {
    "PQ": 200 / 3,
    "SQ": 200 / 3,
    "RQ": 200 / 3,
    "PQ_th": 100.0,
    "SQ_th": 100.0,
    "RQ_th": 100.0,
    "PQ_st": 50.0,
    "SQ_st": 50.0,
    "RQ_st": 50.0,
}
PERFECT_TABLE = (
    "Panoptic Evaluation Results:\n"
    "|        |   PQ    |   SQ    |   RQ    |  #categories  |\n"
    "|:------:|:-------:|:-------:|:-------:|:-------------:|\n"
    "|  All   | 100.000 | 100.000 | 100.000 |       3       |\n"
    "| Things | 100.000 | 100.000 | 100.000 |       1       |\n"
    "| Stuff  | 100.000 | 100.000 | 100.000 |       2       |"
)
PARTIAL_TABLE = (
    "Panoptic Evaluation Results:\n"
    "|        |   PQ   |   SQ    |   RQ   |  #categories  |\n"
    "|:------:|:------:|:-------:|:------:|:-------------:|\n"
    "|  All   | 44.444 | 55.556  | 55.556 |       3       |\n"
    "| Things | 66.667 | 100.000 | 66.667 |       1       |\n"
    "| Stuff  | 33.333 | 33.333  | 50.000 |       2       |"
)


def test_is_a_dataset_evaluator(dataset):
    assert isinstance(COCOPanopticEvaluator(dataset), DatasetEvaluator)


def test_output_dir_is_created_by_constructor(dataset, tmp_path):
    out = tmp_path / "made" / "by" / "evaluator"
    COCOPanopticEvaluator(dataset, str(out))
    assert out.is_dir()
    assert os.listdir(str(out)) == []


def test_perfect_prediction_scores_100(dataset):
    evaluator = COCOPanopticEvaluator(dataset)
    evaluator.reset()
    evaluator.process(
        [INPUT], [{"panoptic_seg": (torch.tensor(GT_IDS), segments(PERFECT_SEGMENTS))}]
    )
    results = evaluator.evaluate()
    assert list(results.keys()) == ["panoptic_seg"]
    assert_scores(results["panoptic_seg"], ALL_100)


def test_partial_prediction_scores(dataset):
    evaluator = COCOPanopticEvaluator(dataset)
    evaluator.reset()
    evaluator.process(
        [INPUT], [{"panoptic_seg": (torch.tensor(PARTIAL_IDS), segments(PARTIAL_SEGMENTS))}]
    )
    res = evaluator.evaluate()["panoptic_seg"]
    assert_scores(res, PARTIAL_EXPECTED)


def test_predictions_json_and_category_ids_in_output_dir(dataset, tmp_path):
    out = tmp_path / "out"
    evaluator = COCOPanopticEvaluator(dataset, str(out))
    evaluator.reset()
    evaluator.process(
        [INPUT], [{"panoptic_seg": (torch.tensor(PARTIAL_IDS), segments(PARTIAL_SEGMENTS))}]
    )
    evaluator.evaluate()
    assert os.listdir(str(out)) == ["predictions.json"]
    with open(str(out / "predictions.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["images"] == [{"id": 1, "file_name": "a.jpg", "width": 4, "height": 4}]
    assert data["categories"] == CATEGORIES
    # contiguous ids are mapped back to dataset ids, "isthing" is dropped,
    # the file name is the input's base name with the extension png
    assert data["annotations"] == [
        {
            "image_id": 1,
            "file_name": "a.png",
            "segments_info": [
                {"id": 1, "category_id": 7},
                {"id": 3, "category_id": 21},
                {"id": 4, "category_id": 30},
            ],
        }
    ]


def test_segments_without_isthing_keep_their_category_id(dataset, tmp_path):
    out = tmp_path / "out"
    evaluator = COCOPanopticEvaluator(dataset, str(out))
    evaluator.reset()
    direct = [
        {"id": 1, "category_id": 7},
        {"id": 2, "category_id": 7},
        {"id": 3, "category_id": 21},
        {"id": 4, "category_id": 30},
    ]
    evaluator.process([INPUT], [{"panoptic_seg": (torch.tensor(GT_IDS), direct)}])
    res = evaluator.evaluate()["panoptic_seg"]
    assert_scores(res, ALL_100)
    with open(str(out / "predictions.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["annotations"][0]["segments_info"] == [
        {"id": 1, "category_id": 7},
        {"id": 2, "category_id": 7},
        {"id": 3, "category_id": 21},
        {"id": 4, "category_id": 30},
    ]


def test_segments_info_none_is_derived_from_label_divisor(dataset, tmp_path):
    out = tmp_path / "out"
    evaluator = COCOPanopticEvaluator(dataset, str(out))
    evaluator.reset()
    # category * 1000 + instance, -1 is void
    panoptic = torch.tensor(
        [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [1000, 1000, 1000, 1000],
            [2000, 2000, -1, -1],
        ],
        dtype=torch.int32,
    )
    evaluator.process([INPUT], [{"panoptic_seg": (panoptic, None)}])
    res = evaluator.evaluate()["panoptic_seg"]
    with open(str(out / "predictions.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    # ids are the labels plus one, void is left out
    assert data["annotations"][0]["segments_info"] == [
        {"id": 1, "category_id": 7},
        {"id": 2, "category_id": 7},
        {"id": 1001, "category_id": 21},
        {"id": 2001, "category_id": 30},
    ]
    assert_scores(res, NONE_EXPECTED)


def test_reset_drops_earlier_predictions(dataset, tmp_path):
    out = tmp_path / "out"
    evaluator = COCOPanopticEvaluator(dataset, str(out))
    evaluator.reset()
    evaluator.process(
        [INPUT], [{"panoptic_seg": (torch.tensor(PARTIAL_IDS), segments(PARTIAL_SEGMENTS))}]
    )
    first = evaluator.evaluate()["panoptic_seg"]
    assert_scores(first, PARTIAL_EXPECTED)
    evaluator.reset()
    evaluator.process(
        [INPUT], [{"panoptic_seg": (torch.tensor(GT_IDS), segments(PERFECT_SEGMENTS))}]
    )
    second = evaluator.evaluate()["panoptic_seg"]
    assert_scores(second, ALL_100)
    with open(str(out / "predictions.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["annotations"]) == 1
    assert len(data["annotations"][0]["segments_info"]) == 4


def run_program(argv):
    """Runs the program, returns the messages it logs and its exit code."""
    messages = []

    class Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    handler = Collect()
    program_logger = setup_logger()
    program_logger.addHandler(handler)
    old_argv = sys.argv
    sys.argv = ["panoptic_evaluation.py"] + list(argv)
    code = None
    try:
        runpy.run_module("detectron2.evaluation.panoptic_evaluation", run_name="__main__")
    except SystemExit as e:
        code = e.code
    finally:
        sys.argv = old_argv
        program_logger.removeHandler(handler)
    return messages, code


def write_prediction(root, ids, segment_infos):
    pred_dir = root / "pred_png"
    pred_dir.mkdir(parents=True)
    write_png(pred_dir / "a.png", ids)
    pred_json = root / "pred.json"
    data = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 4, "height": 4}],
        "annotations": [{"image_id": 1, "file_name": "a.png", "segments_info": segment_infos}],
        "categories": CATEGORIES,
    }
    pred_json.write_text(json.dumps(data), encoding="utf-8")
    return pred_json, pred_dir


def test_program_reports_table_for_perfect_prediction(tmp_path):
    gt_json, gt_dir = write_ground_truth(tmp_path / "data")
    pred_json, pred_dir = write_prediction(
        tmp_path / "pred",
        GT_IDS,
        [{"id": s["id"], "category_id": s["category_id"]} for s in GT_SEGMENTS],
    )
    messages, code = run_program(
        [
            "--gt-json",
            str(gt_json),
            "--gt-dir",
            str(gt_dir),
            "--pred-json",
            str(pred_json),
            "--pred-dir",
            str(pred_dir),
        ]
    )
    assert code is None
    assert messages == [PERFECT_TABLE]


def test_program_reports_table_for_partial_prediction(tmp_path):
    gt_json, gt_dir = write_ground_truth(tmp_path / "data")
    pred_json, pred_dir = write_prediction(
        tmp_path / "pred",
        PARTIAL_IDS,
        [{"id": 1, "category_id": 7}, {"id": 3, "category_id": 21}, {"id": 4, "category_id": 30}],
    )
    messages, code = run_program(
        [
            "--pred-dir",
            str(pred_dir),
            "--pred-json",
            str(pred_json),
            "--gt-dir",
            str(gt_dir),
            "--gt-json",
            str(gt_json),
        ]
    )
    assert code is None
    assert messages == [PARTIAL_TABLE]


def test_program_rejects_unknown_option(capsys):
    messages, code = run_program(["--no-such-option", "x"])
    assert code == 2
    assert messages == []
    assert "--no-such-option" in capsys.readouterr().err
