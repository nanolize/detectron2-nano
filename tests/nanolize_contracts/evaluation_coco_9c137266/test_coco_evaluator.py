"""Behavior of detectron2.evaluation.COCOEvaluator on tiny hand-made datasets."""
import contextlib
import io
import json
import logging
import math
import os
import pickle

import pytest
import torch

from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.evaluation import COCOEvaluator
from detectron2.structures import Boxes, BoxMode, Instances

BBOX_KEYS = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
NAN = float("nan")

IMAGES = [
    {"id": 1, "width": 200, "height": 200, "file_name": "a.jpg"},
    {"id": 2, "width": 200, "height": 200, "file_name": "b.jpg"},
]
CATS = [{"id": 3, "name": "cat"}, {"id": 7, "name": "dog"}]


def ann(ann_id, image_id, category_id, box, **extra):
    record = {
        "id": ann_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": box,
        "area": box[2] * box[3],
        "iscrowd": 0,
    }
    record.update(extra)
    return record


# image 1: a small cat and a medium dog; image 2: a large cat
ANNS = [
    ann(1, 1, 3, [10, 10, 20, 20]),
    ann(2, 1, 7, [50, 50, 50, 50]),
    ann(3, 2, 3, [20, 20, 120, 120]),
]


def register(tmp_path, images=IMAGES, anns=ANNS, cats=CATS, **metadata):
    """Write a COCO json below tmp_path and register it under a name of its own."""
    name = "nlz_coco_" + tmp_path.name
    path = tmp_path / "gt.json"
    content = {"images": images, "categories": cats}
    if anns is not None:
        content["annotations"] = anns
    path.write_text(json.dumps(content), encoding="utf-8")
    MetadataCatalog.get(name).set(json_file=str(path), **metadata)
    return name


def register_mapped(tmp_path, anns=ANNS):
    return register(
        tmp_path,
        anns=anns,
        thing_classes=["cat", "dog"],
        thing_dataset_id_to_contiguous_id={3: 0, 7: 1},
    )


def inst(boxes, scores, classes, **fields):
    return Instances(
        (200, 200),
        pred_boxes=Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)),
        scores=torch.tensor(scores, dtype=torch.float32),
        pred_classes=torch.tensor(classes, dtype=torch.int64),
        **fields,
    )


def run(evaluator, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return evaluator.evaluate(**kwargs)


def check(actual, expected):
    """Same keys in the same order and the same numbers, NaN where NaN is expected."""
    assert list(actual) == list(expected)
    for key, value in expected.items():
        if math.isnan(value):
            assert math.isnan(actual[key]), key
        else:
            assert actual[key] == pytest.approx(value, abs=1e-6), key


def feed_perfect(evaluator, classes=(0, 1, 0)):
    evaluator.process(
        [{"image_id": 1}],
        [{"instances": inst([[10, 10, 30, 30], [50, 50, 100, 100]], [0.75, 0.5], classes[:2])}],
    )
    evaluator.process(
        [{"image_id": 2}], [{"instances": inst([[20, 20, 140, 140]], [0.25], classes[2:])}]
    )


@pytest.mark.parametrize("use_fast_impl", [True, False])
def test_perfect_boxes_give_100_with_per_category_ap(tmp_path, use_fast_impl):
    evaluator = COCOEvaluator(
        register_mapped(tmp_path), distributed=False, use_fast_impl=use_fast_impl
    )
    evaluator.reset()
    feed_perfect(evaluator)
    results = run(evaluator)
    assert isinstance(results, dict)
    assert list(results) == ["bbox"]
    expected = dict.fromkeys(BBOX_KEYS + ["AP-cat", "AP-dog"], 100.0)
    check(results["bbox"], expected)
    assert all(isinstance(v, float) for v in results["bbox"].values())


@pytest.mark.parametrize("use_fast_impl", [True, False])
def test_imperfect_boxes_pin_metric_values(tmp_path, use_fast_impl):
    evaluator = COCOEvaluator(
        register_mapped(tmp_path), distributed=False, use_fast_impl=use_fast_impl
    )
    evaluator.reset()
    # the cat of image 2 is missed, the dog box overlaps its ground truth with IoU 0.8
    evaluator.process(
        [{"image_id": 1}],
        [{"instances": inst([[10, 10, 30, 30], [50, 50, 100, 90]], [0.75, 0.5], [0, 1])}],
    )
    results = run(evaluator)
    check(
        results["bbox"],
        {
            "AP": 60.24752475247524,
            "AP50": 75.24752475247524,
            "AP75": 75.24752475247524,
            "APs": 100.0,
            "APm": 70.0,
            "APl": 0.0,
            "AP-cat": 50.495049504950494,
            "AP-dog": 70.0,
        },
    )


def test_default_distributed_evaluator_works_in_a_single_process(tmp_path):
    evaluator = COCOEvaluator(register_mapped(tmp_path))
    evaluator.reset()
    feed_perfect(evaluator)
    results = run(evaluator)
    check(results["bbox"], dict.fromkeys(BBOX_KEYS + ["AP-cat", "AP-dog"], 100.0))


def test_img_ids_restrict_the_evaluated_images(tmp_path):
    name = register_mapped(tmp_path)
    evaluator = COCOEvaluator(name, distributed=False)
    evaluator.reset()
    feed_perfect(evaluator)
    # image 1 has no large object: its metric cannot be computed
    only_first = run(evaluator, img_ids=[1])
    expected = dict.fromkeys(BBOX_KEYS + ["AP-cat", "AP-dog"], 100.0)
    expected["APl"] = NAN
    check(only_first["bbox"], expected)

    evaluator = COCOEvaluator(name, distributed=False)
    evaluator.reset()
    evaluator.process(
        [{"image_id": 1}],
        [{"instances": inst([[10, 10, 30, 30], [50, 50, 100, 100]], [0.75, 0.5], [0, 1])}],
    )
    # image 2 got no prediction: its cat is missed and it has no dog
    only_second = run(evaluator, img_ids=[2])
    check(
        only_second["bbox"],
        {
            "AP": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "APs": NAN,
            "APm": NAN,
            "APl": 0.0,
            "AP-cat": 0.0,
            "AP-dog": NAN,
        },
    )


def test_process_evaluate_reset_sequence(tmp_path):
    # no category mapping in the metadata: predicted classes are dataset ids
    evaluator = COCOEvaluator(register(tmp_path), ("bbox",), distributed=False)
    evaluator.reset()
    evaluator.process(
        [{"image_id": 1}],
        [{"instances": inst([[10, 10, 30, 30], [50, 50, 100, 90]], [0.75, 0.5], [3, 7])}],
    )
    first = run(evaluator)
    partial = {
        "AP": 60.24752475247524,
        "AP50": 75.24752475247524,
        "AP75": 75.24752475247524,
        "APs": 100.0,
        "APm": 70.0,
        "APl": 0.0,
    }
    assert list(first) == ["bbox"]
    check(first["bbox"], partial)

    # the caller's copy can be changed without touching what the evaluator holds
    first["bbox"]["AP"] = -5.0
    first["extra"] = 1
    second = run(evaluator)
    assert list(second) == ["bbox"]
    check(second["bbox"], partial)

    # a further process() call adds to what was collected
    evaluator.process([{"image_id": 2}], [{"instances": inst([[20, 20, 140, 140]], [0.25], [3])}])
    third = run(evaluator)
    check(
        third["bbox"],
        {"AP": 85.0, "AP50": 100.0, "AP75": 100.0, "APs": 100.0, "APm": 70.0, "APl": 100.0},
    )

    # reset() drops everything
    evaluator.reset()
    assert run(evaluator) == {}

    # and the evaluator is usable again
    evaluator.process([{"image_id": 2}], [{"instances": inst([[20, 20, 140, 140]], [0.25], [3])}])
    fourth = run(evaluator, img_ids=[2])
    check(
        fourth["bbox"],
        {"AP": 100.0, "AP50": 100.0, "AP75": 100.0, "APs": NAN, "APm": NAN, "APl": 100.0},
    )


def test_no_predictions_returns_empty_dict_and_warns(tmp_path, caplog):
    evaluator = COCOEvaluator(register_mapped(tmp_path), distributed=False)
    evaluator.reset()
    # an output with neither "instances" nor "proposals" is not a prediction
    evaluator.process([{"image_id": 1}, {"image_id": 2}], [{}, {"sem_seg": torch.zeros(1)}])
    with caplog.at_level(logging.WARNING):
        results = run(evaluator)
    assert results == {}
    assert "[COCOEvaluator] Did not receive valid predictions." in caplog.text


def test_instances_without_any_detection_give_nan_metrics(tmp_path):
    evaluator = COCOEvaluator(register_mapped(tmp_path), distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": inst([], [], [])}])
    results = run(evaluator)
    assert list(results) == ["bbox"]
    # no per-category entries here
    check(results["bbox"], dict.fromkeys(BBOX_KEYS, NAN))


def test_predicted_class_outside_the_dataset_is_refused(tmp_path):
    evaluator = COCOEvaluator(register_mapped(tmp_path), distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": inst([[10, 10, 30, 30]], [0.5], [2])}])
    with pytest.raises(AssertionError) as info:
        run(evaluator)
    assert str(info.value) == (
        "A prediction has class=2, but the dataset only has 2 classes and "
        "predicted class id should be in [0, 1]."
    )


def test_largest_valid_class_is_accepted(tmp_path):
    evaluator = COCOEvaluator(register_mapped(tmp_path), distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": inst([[50, 50, 100, 100]], [0.5], [1])}])
    results = run(evaluator)
    assert results["bbox"]["AP-dog"] == pytest.approx(100.0, abs=1e-6)
    assert results["bbox"]["AP-cat"] == pytest.approx(0.0, abs=1e-6)


def test_unknown_task_is_refused(tmp_path):
    evaluator = COCOEvaluator(register_mapped(tmp_path), ("foo",), distributed=False)
    evaluator.reset()
    feed_perfect(evaluator)
    with pytest.raises(AssertionError) as info:
        run(evaluator)
    assert str(info.value) == "Got unknown task: foo!"


def test_output_dir_receives_predictions_and_coco_results(tmp_path):
    out = tmp_path / "out" / "nested"
    evaluator = COCOEvaluator(register_mapped(tmp_path), distributed=False, output_dir=str(out))
    evaluator.reset()
    feed_perfect(evaluator)
    assert not out.exists()
    run(evaluator)
    assert sorted(os.listdir(out)) == ["coco_instances_results.json", "instances_predictions.pth"]
    # the json file holds the dataset's category ids and XYWH boxes
    written = json.loads((out / "coco_instances_results.json").read_text(encoding="utf-8"))
    assert written == [
        {"image_id": 1, "category_id": 3, "bbox": [10.0, 10.0, 20.0, 20.0], "score": 0.75},
        {"image_id": 1, "category_id": 7, "bbox": [50.0, 50.0, 50.0, 50.0], "score": 0.5},
        {"image_id": 2, "category_id": 3, "bbox": [20.0, 20.0, 120.0, 120.0], "score": 0.25},
    ]
    saved = torch.load(str(out / "instances_predictions.pth"))
    assert [p["image_id"] for p in saved] == [1, 2]
    assert [len(p["instances"]) for p in saved] == [2, 1]
    assert saved[1]["instances"][0]["bbox"] == [20.0, 20.0, 120.0, 120.0]
    assert saved[1]["instances"][0]["score"] == 0.25
    assert saved[1]["instances"][0]["image_id"] == 2


def test_dataset_without_annotations_only_dumps_results(tmp_path):
    name = register(
        tmp_path,
        anns=None,
        thing_classes=["cat", "dog"],
        thing_dataset_id_to_contiguous_id={3: 0, 7: 1},
    )
    out = tmp_path / "out"
    evaluator = COCOEvaluator(name, distributed=False, output_dir=str(out))
    evaluator.reset()
    feed_perfect(evaluator)
    results = run(evaluator)
    assert results == {}
    written = json.loads((out / "coco_instances_results.json").read_text(encoding="utf-8"))
    assert [(r["image_id"], r["category_id"]) for r in written] == [(1, 3), (1, 7), (2, 3)]
    assert (out / "instances_predictions.pth").is_file()


def test_dataset_without_json_file_needs_output_dir(tmp_path):
    with pytest.raises(ValueError) as info:
        COCOEvaluator("nlz_coco_no_json_" + tmp_path.name)
    assert str(info.value) == (
        "output_dir must be provided to COCOEvaluator for datasets not in COCO format."
    )


def test_dataset_in_standard_format_is_converted_into_output_dir(tmp_path):
    name = "nlz_coco_std_" + tmp_path.name

    def dicts():
        return [
            {
                "file_name": "a.jpg",
                "image_id": 1,
                "height": 200,
                "width": 200,
                "annotations": [
                    {
                        "bbox": [10, 10, 30, 30],
                        "bbox_mode": BoxMode.XYXY_ABS,
                        "category_id": 0,
                        "iscrowd": 0,
                    },
                    {
                        "bbox": [50, 50, 100, 100],
                        "bbox_mode": BoxMode.XYXY_ABS,
                        "category_id": 1,
                        "iscrowd": 0,
                    },
                ],
            },
            {
                "file_name": "b.jpg",
                "image_id": 2,
                "height": 200,
                "width": 200,
                "annotations": [
                    {
                        "bbox": [20, 20, 140, 140],
                        "bbox_mode": BoxMode.XYXY_ABS,
                        "category_id": 0,
                        "iscrowd": 0,
                    }
                ],
            },
        ]

    DatasetCatalog.register(name, dicts)
    MetadataCatalog.get(name).set(thing_classes=["cat", "dog"])
    out = tmp_path / "out"
    out.mkdir()
    evaluator = COCOEvaluator(name, distributed=False, output_dir=str(out))
    cache = out / (name + "_coco_format.json")
    assert cache.is_file()
    assert MetadataCatalog.get(name).json_file == str(cache)
    converted = json.loads(cache.read_text(encoding="utf-8"))
    assert [a["bbox"] for a in converted["annotations"]] == [
        [10.0, 10.0, 20.0, 20.0],
        [50.0, 50.0, 50.0, 50.0],
        [20.0, 20.0, 120.0, 120.0],
    ]
    evaluator.reset()
    feed_perfect(evaluator)
    results = run(evaluator)
    check(results["bbox"], dict.fromkeys(BBOX_KEYS + ["AP-cat", "AP-dog"], 100.0))


@pytest.mark.parametrize(
    "max_dets, expected_ap, expected_aps",
    [(None, 4.0, 100.0), (20, 0.0, 0.0), (25, 4.0, 100.0), (300, 4.0, 100.0)],
)
def test_max_dets_per_image_limits_the_detections_that_count(
    tmp_path, max_dets, expected_ap, expected_aps
):
    name = register(tmp_path, images=IMAGES[:1], anns=[ANNS[0]], cats=CATS[:1])
    evaluator = COCOEvaluator(name, distributed=False, max_dets_per_image=max_dets)
    evaluator.reset()
    # 24 confident misses, then the one correct box with the lowest score (rank 25)
    boxes = [[100 + i, 100, 150 + i, 150] for i in range(24)] + [[10, 10, 30, 30]]
    scores = [0.99 - 0.01 * i for i in range(24)] + [0.1]
    evaluator.process([{"image_id": 1}], [{"instances": inst(boxes, scores, [3] * 25)}])
    results = run(evaluator)
    check(
        results["bbox"],
        {
            "AP": expected_ap,
            "AP50": expected_ap,
            "AP75": expected_ap,
            "APs": expected_aps,
            "APm": NAN,
            "APl": NAN,
        },
    )


def proposals(boxes, logits):
    return Instances(
        (200, 200),
        proposal_boxes=Boxes(torch.tensor(boxes, dtype=torch.float32)),
        objectness_logits=torch.tensor(logits, dtype=torch.float32),
    )


def test_box_proposals_average_recall_and_dump(tmp_path):
    out = tmp_path / "out"
    evaluator = COCOEvaluator(register(tmp_path), distributed=False, output_dir=str(out))
    evaluator.reset()
    evaluator.process(
        [{"image_id": 1}, {"image_id": 2}],
        [
            {"proposals": proposals([[10, 10, 30, 30], [0, 0, 5, 5]], [2.0, 1.0])},
            # covers two thirds of the large cat
            {"proposals": proposals([[20, 20, 140, 100]], [0.5])},
        ],
    )
    results = run(evaluator)
    assert list(results) == ["box_proposals"]
    res = results["box_proposals"]
    assert list(res) == [
        "AR@100",
        "ARs@100",
        "ARm@100",
        "ARl@100",
        "AR@1000",
        "ARs@1000",
        "ARm@1000",
        "ARl@1000",
    ]
    for limit in ("100", "1000"):
        assert res["AR@" + limit] == pytest.approx(46.6666667, abs=1e-3)
        assert res["ARs@" + limit] == pytest.approx(100.0, abs=1e-3)
        assert res["ARm@" + limit] == pytest.approx(0.0, abs=1e-3)
        assert res["ARl@" + limit] == pytest.approx(40.0, abs=1e-3)

    assert sorted(os.listdir(out)) == ["box_proposals.pkl", "instances_predictions.pth"]
    with open(out / "box_proposals.pkl", "rb") as f:
        dumped = pickle.load(f)
    assert sorted(dumped) == ["bbox_mode", "boxes", "ids", "objectness_logits"]
    assert dumped["ids"] == [1, 2]
    assert dumped["bbox_mode"] == BoxMode.XYXY_ABS.value == 0
    assert [b.tolist() for b in dumped["boxes"]] == [
        [[10.0, 10.0, 30.0, 30.0], [0.0, 0.0, 5.0, 5.0]],
        [[20.0, 20.0, 140.0, 100.0]],
    ]
    assert [x.tolist() for x in dumped["objectness_logits"]] == [[2.0, 1.0], [0.5]]


SEGM_ANNS = [
    ann(1, 1, 3, [10, 10, 20, 20], segmentation=[[10, 10, 30, 10, 30, 30, 10, 30]]),
    ann(2, 1, 3, [50, 50, 50, 50], segmentation=[[50, 50, 100, 50, 100, 100, 50, 100]]),
]


def masks(*rects):
    m = torch.zeros(len(rects), 200, 200, dtype=torch.bool)
    for i, (x0, y0, x1, y1) in enumerate(rects):
        m[i, y0:y1, x0:x1] = True
    return m


def test_masks_add_the_segm_task(tmp_path):
    name = register(tmp_path, images=IMAGES[:1], anns=SEGM_ANNS, cats=CATS[:1])
    boxes = [[10, 10, 30, 30], [50, 50, 100, 100]]

    evaluator = COCOEvaluator(name, distributed=False)
    evaluator.reset()
    perfect = masks((10, 10, 30, 30), (50, 50, 100, 100))
    evaluator.process(
        [{"image_id": 1}], [{"instances": inst(boxes, [0.75, 0.5], [3, 3], pred_masks=perfect)}]
    )
    results = run(evaluator)
    assert list(results) == ["bbox", "segm"]
    full = dict.fromkeys(BBOX_KEYS, 100.0)
    full["APl"] = NAN
    check(results["bbox"], full)
    check(results["segm"], full)

    # the second mask covers 60% of its object: boxes stay perfect, masks do not
    evaluator = COCOEvaluator(name, distributed=False)
    evaluator.reset()
    partial = masks((10, 10, 30, 30), (50, 50, 100, 80))
    evaluator.process(
        [{"image_id": 1}], [{"instances": inst(boxes, [0.75, 0.5], [3, 3], pred_masks=partial)}]
    )
    results = run(evaluator)
    check(results["bbox"], full)
    check(
        results["segm"],
        {
            "AP": 65.34653465346535,
            "AP50": 100.0,
            "AP75": 50.495049504950494,
            "APs": 100.0,
            "APm": 30.0,
            "APl": NAN,
        },
    )


def test_tasks_argument_limits_tasks_and_masks_are_dumped_as_rle(tmp_path):
    name = register(tmp_path, images=IMAGES[:1], anns=SEGM_ANNS, cats=CATS[:1])
    out = tmp_path / "out"
    evaluator = COCOEvaluator(name, ("bbox",), distributed=False, output_dir=str(out))
    evaluator.reset()
    evaluator.process(
        [{"image_id": 1}],
        [{"instances": inst([[10, 10, 30, 30]], [0.75], [3], pred_masks=masks((10, 10, 12, 11)))}],
    )
    results = run(evaluator)
    assert list(results) == ["bbox"]
    check(
        results["bbox"],
        {
            "AP": 50.495049504950494,
            "AP50": 50.495049504950494,
            "AP75": 50.495049504950494,
            "APs": 100.0,
            "APm": 0.0,
            "APl": NAN,
        },
    )
    written = json.loads((out / "coco_instances_results.json").read_text(encoding="utf-8"))
    assert written == [
        {
            "image_id": 1,
            "category_id": 3,
            "bbox": [10.0, 10.0, 20.0, 20.0],
            "score": 0.75,
            "segmentation": {"size": [200, 200], "counts": "jn11W60ffT1"},
        }
    ]


KPT_ANNS = [
    ann(1, 1, 1, [10, 10, 100, 100], keypoints=[20, 20, 2, 60, 30, 2, 40, 90, 2], num_keypoints=3)
]
KPT_CATS = [{"id": 1, "name": "person", "keypoints": ["a", "b", "c"], "skeleton": []}]
KPT_KEYS = ["AP", "AP50", "AP75", "APm", "APl"]


def keypoints(offset):
    return torch.tensor(
        [
            [
                [20 + offset, 20 + offset, 1.0],
                [60 + offset, 30 + offset, 1.0],
                [40 + offset, 90 + offset, 1.0],
            ]
        ]
    )


def kpt_instances(offset):
    return inst([[10, 10, 110, 110]], [0.75], [1], pred_keypoints=keypoints(offset))


def test_keypoints_task_with_custom_sigmas(tmp_path):
    name = register(tmp_path, images=IMAGES[:1], anns=KPT_ANNS, cats=KPT_CATS)
    out = tmp_path / "out"
    evaluator = COCOEvaluator(
        name, distributed=False, kpt_oks_sigmas=(0.1, 0.1, 0.1), output_dir=str(out)
    )
    evaluator.reset()
    # predictions are continuous coordinates: pixel index + 0.5 is an exact hit
    evaluator.process([{"image_id": 1}], [{"instances": kpt_instances(0.5)}])
    results = run(evaluator)
    assert list(results) == ["bbox", "keypoints"]
    check(
        results["bbox"],
        {"AP": 100.0, "AP50": 100.0, "AP75": 100.0, "APs": NAN, "APm": NAN, "APl": 100.0},
    )
    check(
        results["keypoints"],
        {"AP": 100.0, "AP50": 100.0, "AP75": 100.0, "APm": NAN, "APl": 100.0},
    )
    written = json.loads((out / "coco_instances_results.json").read_text(encoding="utf-8"))
    assert written[0]["keypoints"] == [20.0, 20.0, 1.0, 60.0, 30.0, 1.0, 40.0, 90.0, 1.0]

    # keypoints 8 pixels off: still a match at IoU 0.5 and 0.75, not at the strictest ones
    evaluator = COCOEvaluator(name, distributed=False, kpt_oks_sigmas=(0.1, 0.1, 0.1))
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": kpt_instances(8.5)}])
    results = run(evaluator)
    check(
        results["keypoints"],
        {"AP": 80.0, "AP50": 100.0, "AP75": 100.0, "APm": NAN, "APl": 80.0},
    )


def test_keypoint_count_must_agree_with_the_sigmas(tmp_path):
    name = register(tmp_path, images=IMAGES[:1], anns=KPT_ANNS, cats=KPT_CATS)
    # the default sigmas are COCO's 17
    evaluator = COCOEvaluator(name, distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": kpt_instances(0.5)}])
    with pytest.raises(AssertionError) as info:
        run(evaluator)
    assert str(info.value) == (
        "[COCOEvaluator] Prediction contain 3 keypoints. "
        "Ground truth contains 3 keypoints. "
        "The length of cfg.TEST.KEYPOINT_OKS_SIGMAS is 17. "
        "They have to agree with each other. For meaning of OKS, please refer to "
        "http://cocodataset.org/#keypoints-eval."
    )


def test_config_as_tasks_is_deprecated_and_supplies_the_sigmas(tmp_path, caplog):
    name = register(tmp_path, images=IMAGES[:1], anns=KPT_ANNS, cats=KPT_CATS)
    cfg = get_cfg()
    cfg.TEST.KEYPOINT_OKS_SIGMAS = [0.1, 0.1, 0.1]
    with caplog.at_level(logging.WARNING):
        evaluator = COCOEvaluator(name, cfg, distributed=False)
    assert (
        "COCO Evaluator instantiated using config, this is deprecated behavior."
        " Please pass in explicit arguments instead."
    ) in caplog.text
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": kpt_instances(0.5)}])
    results = run(evaluator)
    # tasks are inferred from the predictions, the sigmas come from the config
    assert list(results) == ["bbox", "keypoints"]
    check(
        results["keypoints"],
        {"AP": 100.0, "AP50": 100.0, "AP75": 100.0, "APm": NAN, "APl": 100.0},
    )
