"""RotatedCOCOEvaluator and the C++-backed COCOeval_opt on tiny hand-made data."""
import contextlib
import io
import json
import math
import os

import numpy as np
import pytest
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detectron2.data import MetadataCatalog
from detectron2.evaluation import RotatedCOCOEvaluator
from detectron2.evaluation.fast_eval_api import COCOeval_opt
from detectron2.structures import Boxes, Instances, RotatedBoxes

BBOX_KEYS = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
NAN = float("nan")
IMAGES = [
    {"id": 1, "width": 200, "height": 200, "file_name": "a.jpg"},
    {"id": 2, "width": 200, "height": 200, "file_name": "b.jpg"},
]
CATS = [{"id": 3, "name": "cat"}, {"id": 7, "name": "dog"}]


def ann(ann_id, image_id, category_id, box):
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": box,
        "area": box[2] * box[3],
        "iscrowd": 0,
    }


def write_gt(tmp_path, images, anns, cats):
    path = tmp_path / "gt.json"
    content = {"images": images, "categories": cats, "annotations": anns}
    path.write_text(json.dumps(content), encoding="utf-8")
    return str(path)


def register(tmp_path, images, anns, cats, **metadata):
    name = "nlz_rot_" + tmp_path.name
    MetadataCatalog.get(name).set(json_file=write_gt(tmp_path, images, anns, cats), **metadata)
    return name


def rotated(boxes, scores, classes):
    return Instances(
        (200, 200),
        pred_boxes=RotatedBoxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5)),
        scores=torch.tensor(scores, dtype=torch.float32),
        pred_classes=torch.tensor(classes, dtype=torch.int64),
    )


def upright(boxes, scores, classes):
    return Instances(
        (200, 200),
        pred_boxes=Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)),
        scores=torch.tensor(scores, dtype=torch.float32),
        pred_classes=torch.tensor(classes, dtype=torch.int64),
    )


def run(evaluator, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return evaluator.evaluate(**kwargs)


def check(actual, expected):
    assert list(actual) == list(expected)
    for key, value in expected.items():
        if math.isnan(value):
            assert math.isnan(actual[key]), key
        else:
            assert actual[key] == pytest.approx(value, abs=1e-6), key


# a 40x10 cat and a 30x30 dog, both given as (cx, cy, w, h, angle)
ROTATED_ANNS = [ann(1, 1, 3, [50, 50, 40, 10, 0]), ann(2, 1, 7, [120, 120, 30, 30, 0])]


def rotated_dataset(tmp_path):
    return register(
        tmp_path,
        IMAGES[:1],
        ROTATED_ANNS,
        CATS,
        thing_classes=["cat", "dog"],
        thing_dataset_id_to_contiguous_id={3: 0, 7: 1},
    )


def test_instances_to_json_keeps_rotated_boxes(tmp_path):
    evaluator = RotatedCOCOEvaluator(rotated_dataset(tmp_path), distributed=False)
    result = evaluator.instances_to_json(
        rotated([[50, 50, 40, 10, 30.5], [1, 2, 3, 4, -5]], [0.5, 0.25], [1, 0]), 7
    )
    assert result == [
        {"image_id": 7, "category_id": 1, "bbox": [50.0, 50.0, 40.0, 10.0, 30.5], "score": 0.5},
        {"image_id": 7, "category_id": 0, "bbox": [1.0, 2.0, 3.0, 4.0, -5.0], "score": 0.25},
    ]
    assert list(result[0]) == ["image_id", "category_id", "bbox", "score"]


def test_instances_to_json_converts_upright_boxes_to_xywh(tmp_path):
    evaluator = RotatedCOCOEvaluator(rotated_dataset(tmp_path), distributed=False)
    result = evaluator.instances_to_json(upright([[10, 20, 30, 60]], [0.5], [1]), "img")
    assert result == [
        {"image_id": "img", "category_id": 1, "bbox": [10.0, 20.0, 20.0, 40.0], "score": 0.5}
    ]


def test_instances_to_json_of_no_instance_is_empty(tmp_path):
    evaluator = RotatedCOCOEvaluator(rotated_dataset(tmp_path), distributed=False)
    assert evaluator.instances_to_json(rotated([], [], []), 3) == []
    assert evaluator.instances_to_json(upright([], [], []), 3) == []


@pytest.mark.parametrize(
    "boxes, expected",
    [
        # identical boxes
        (
            [[50, 50, 40, 10, 0], [120, 120, 30, 30, 0]],
            {"AP": 100.0, "AP50": 100.0, "AP75": 100.0, "AP-cat": 100.0, "AP-dog": 100.0},
        ),
        # half a turn, and a quarter turn of a square: the same regions
        (
            [[50, 50, 40, 10, 180], [120, 120, 30, 30, 90]],
            {"AP": 100.0, "AP50": 100.0, "AP75": 100.0, "AP-cat": 100.0, "AP-dog": 100.0},
        ),
        # a quarter turn of the long box leaves an IoU of 1/7
        (
            [[50, 50, 40, 10, 90], [120, 120, 30, 30, 0]],
            {"AP": 50.0, "AP50": 50.0, "AP75": 50.0, "AP-cat": 0.0, "AP-dog": 100.0},
        ),
        # width and height swapped plus a quarter turn is the same region;
        # a square turned by 45 degrees overlaps with IoU of about 0.71
        (
            [[50, 50, 10, 40, 90], [120, 120, 30, 30, 45]],
            {"AP": 75.0, "AP50": 100.0, "AP75": 50.0, "AP-cat": 100.0, "AP-dog": 50.0},
        ),
    ],
)
def test_rotated_boxes_are_scored_by_rotated_iou(tmp_path, boxes, expected):
    evaluator = RotatedCOCOEvaluator(rotated_dataset(tmp_path), distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": rotated(boxes, [0.75, 0.5], [0, 1])}])
    results = run(evaluator)
    assert isinstance(results, dict)
    assert list(results) == ["bbox"]
    res = results["bbox"]
    assert list(res) == BBOX_KEYS + ["AP-cat", "AP-dog"]
    for key, value in expected.items():
        assert res[key] == pytest.approx(value, abs=1e-6), key
    # both objects are small
    assert res["APs"] == pytest.approx(expected["AP"], abs=1e-6)
    assert math.isnan(res["APm"]) and math.isnan(res["APl"])


def test_rotated_results_are_dumped_with_dataset_category_ids(tmp_path):
    out = tmp_path / "out"
    evaluator = RotatedCOCOEvaluator(
        rotated_dataset(tmp_path), distributed=False, output_dir=str(out)
    )
    evaluator.reset()
    evaluator.process(
        [{"image_id": 1}],
        [{"instances": rotated([[50, 50, 10, 40, 90], [120, 120, 30, 30, 45]], [0.75, 0.5], [0, 1])}],
    )
    run(evaluator)
    assert sorted(os.listdir(out)) == ["coco_instances_results.json", "instances_predictions.pth"]
    written = json.loads((out / "coco_instances_results.json").read_text(encoding="utf-8"))
    assert written == [
        {"image_id": 1, "category_id": 3, "bbox": [50.0, 50.0, 10.0, 40.0, 90.0], "score": 0.75},
        {"image_id": 1, "category_id": 7, "bbox": [120.0, 120.0, 30.0, 30.0, 45.0], "score": 0.5},
    ]


def test_rotated_predictions_against_upright_ground_truth(tmp_path):
    # ground truth in XYWH: the same region as the rotated box centred at (50, 50)
    name = register(tmp_path, IMAGES[:1], [ann(1, 1, 3, [30, 45, 40, 10])], CATS[:1])
    full = {"AP": 100.0, "AP50": 100.0, "AP75": 100.0, "APs": 100.0, "APm": NAN, "APl": NAN}

    evaluator = RotatedCOCOEvaluator(name, distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": rotated([[50, 50, 40, 10, 0]], [0.5], [3])}])
    check(run(evaluator)["bbox"], full)

    # upright XYXY predictions are converted to XYWH
    evaluator = RotatedCOCOEvaluator(name, distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": upright([[30, 45, 70, 55]], [0.5], [3])}])
    check(run(evaluator)["bbox"], full)

    # a rotated box elsewhere is a miss
    evaluator = RotatedCOCOEvaluator(name, distributed=False)
    evaluator.reset()
    evaluator.process(
        [{"image_id": 1}], [{"instances": rotated([[150, 150, 40, 10, 0]], [0.5], [3])}]
    )
    check(
        run(evaluator)["bbox"],
        {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "APs": 0.0, "APm": NAN, "APl": NAN},
    )


def test_rotated_sequence_empty_instances_then_reset(tmp_path):
    evaluator = RotatedCOCOEvaluator(rotated_dataset(tmp_path), distributed=False)
    evaluator.reset()
    assert run(evaluator) == {}

    # an image without any detection: every metric is NaN, no per-category entry
    evaluator.process([{"image_id": 1}], [{"instances": rotated([], [], [])}])
    results = run(evaluator)
    assert list(results) == ["bbox"]
    check(results["bbox"], dict.fromkeys(BBOX_KEYS, NAN))

    evaluator.reset()
    assert run(evaluator) == {}

    evaluator.process(
        [{"image_id": 1}],
        [{"instances": rotated([[50, 50, 40, 10, 0], [120, 120, 30, 30, 0]], [0.75, 0.5], [0, 1])}],
    )
    assert run(evaluator)["bbox"]["AP"] == pytest.approx(100.0, abs=1e-6)


def test_rotated_evaluator_supports_only_the_bbox_task(tmp_path):
    evaluator = RotatedCOCOEvaluator(rotated_dataset(tmp_path), ("segm",), distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": rotated([[50, 50, 40, 10, 0]], [0.5], [0])}])
    with pytest.raises(AssertionError) as info:
        run(evaluator)
    assert str(info.value) == "[RotatedCOCOEvaluator] Only bbox evaluation is supported"


# ---------------------------------------------------------------- COCOeval_opt

GT_ANNS = [
    ann(1, 1, 3, [10, 10, 20, 20]),
    ann(2, 1, 7, [50, 50, 50, 50]),
    ann(3, 2, 3, [20, 20, 120, 120]),
]
DETECTIONS = [
    {"image_id": 1, "category_id": 3, "bbox": [10, 10, 20, 20], "score": 0.9},
    {"image_id": 1, "category_id": 7, "bbox": [50, 50, 50, 40], "score": 0.8},
    {"image_id": 2, "category_id": 3, "bbox": [150, 150, 20, 20], "score": 0.95},
]


def load(tmp_path, detections=DETECTIONS):
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(write_gt(tmp_path, IMAGES, GT_ANNS, CATS))
        dt = gt.loadRes([dict(d) for d in detections])
    return gt, dt


def test_fast_eval_is_a_cocoeval_and_pins_summary_stats(tmp_path):
    gt, dt = load(tmp_path)
    fast = COCOeval_opt(gt, dt, "bbox")
    assert isinstance(fast, COCOeval)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        fast.evaluate()
        fast.accumulate()
        fast.summarize()
    assert fast.stats.tolist() == pytest.approx(
        [
            0.4762376237623762,
            0.6262376237623762,
            0.6262376237623762,
            0.5,
            0.7,
            0.0,
            0.6,
            0.6,
            0.6,
            1.0,
            0.7,
            0.0,
        ],
        abs=1e-9,
    )
    assert (
        " Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.476"
        in out.getvalue()
    )
    # evaluate() normalises the parameters it ran with
    assert [int(i) for i in fast.params.imgIds] == [1, 2]
    assert [int(c) for c in fast.params.catIds] == [3, 7]


def test_fast_eval_accumulate_shapes_and_values(tmp_path):
    gt, dt = load(tmp_path)
    fast = COCOeval_opt(gt, dt, "bbox")
    fast.evaluate()
    fast.accumulate()
    assert list(fast.eval["counts"]) == [10, 101, 2, 4, 3]
    precision, recall, scores = fast.eval["precision"], fast.eval["recall"], fast.eval["scores"]
    assert isinstance(precision, np.ndarray)
    assert isinstance(recall, np.ndarray)
    assert isinstance(scores, np.ndarray)
    assert precision.shape == (10, 101, 2, 4, 3)
    assert recall.shape == (10, 2, 4, 3)
    assert scores.shape == (10, 101, 2, 4, 3)
    # recall per IoU threshold for (cat, dog), all areas, 100 detections:
    # one of two cats is found; the dog box has IoU 0.8 with its ground truth
    assert np.allclose(recall[:, :, 0, 2], [[0.5, 1.0]] * 7 + [[0.5, 0.0]] * 3, atol=1e-9)
    # precision and score at IoU 0.5 for recall 0, 0.25, 0.5, 0.75 and 1
    assert np.allclose(
        precision[0, ::25, :, 0, 2],
        [[0.5, 1.0], [0.5, 1.0], [0.5, 1.0], [0.0, 1.0], [0.0, 1.0]],
        atol=1e-9,
    )
    assert np.allclose(
        scores[0, ::25, :, 0, 2],
        [[0.95, 0.8], [0.9, 0.8], [0.9, 0.8], [0.0, 0.8], [0.0, 0.8]],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "detections",
    [
        DETECTIONS,
        DETECTIONS[:1],
        DETECTIONS
        + [
            {"image_id": 2, "category_id": 3, "bbox": [25, 25, 110, 120], "score": 0.3},
            {"image_id": 2, "category_id": 7, "bbox": [20, 20, 120, 120], "score": 0.6},
            {"image_id": 1, "category_id": 3, "bbox": [12, 10, 20, 20], "score": 0.99},
        ],
    ],
    ids=["three", "one", "six"],
)
def test_fast_eval_agrees_with_the_official_implementation(tmp_path, detections):
    gt, dt = load(tmp_path, detections)
    with contextlib.redirect_stdout(io.StringIO()):
        fast = COCOeval_opt(gt, dt, "bbox")
        fast.evaluate()
        fast.accumulate()
        fast.summarize()
        official = COCOeval(gt, dt, "bbox")
        official.evaluate()
        official.accumulate()
        official.summarize()
    for key in ("precision", "recall", "scores"):
        assert fast.eval[key].shape == official.eval[key].shape
        assert np.abs(fast.eval[key] - official.eval[key]).max() < 1e-6, key
    assert fast.stats.shape == (12,)
    assert fast.stats.tolist() == pytest.approx(official.stats.tolist(), abs=1e-9)


def test_fast_eval_accumulate_before_evaluate_is_refused_then_works(tmp_path):
    gt, dt = load(tmp_path)
    fast = COCOeval_opt(gt, dt, "bbox")
    with pytest.raises(AssertionError) as info:
        fast.accumulate()
    assert str(info.value) == "evaluate() must be called before accmulate() is called."
    # the failed call leaves the object usable; accumulate() may be repeated
    fast.evaluate()
    fast.accumulate()
    first = fast.eval["precision"].copy()
    fast.accumulate()
    assert fast.eval["precision"].shape == (10, 101, 2, 4, 3)
    assert np.array_equal(fast.eval["precision"], first)
    assert fast.eval["recall"][0, :, 0, 2].tolist() == pytest.approx([0.5, 1.0], abs=1e-9)
