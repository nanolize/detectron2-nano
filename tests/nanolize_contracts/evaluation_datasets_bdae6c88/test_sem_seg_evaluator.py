import json
import math
import os

import numpy as np
import pytest
import torch
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.evaluation import DatasetEvaluator, SemSegEvaluator

GT_A = [
    [0, 0, 1, 1],
    [0, 0, 1, 1],
    [2, 2, 255, 255],
    [2, 2, 255, 255],
]
PRED_A = [
    [0, 0, 1, 1],
    [0, 1, 1, 1],
    [2, 0, 0, 1],
    [2, 2, 2, 2],
]
GT_B = [
    [1, 1, 1, 1],
    [1, 1, 1, 1],
    [2, 2, 2, 2],
    [0, 0, 0, 0],
]
PRED_B = [
    [1, 1, 1, 1],
    [1, 1, 2, 2],
    [2, 2, 2, 2],
    [0, 0, 1, 1],
]

EXPECTED_A = {
    "mIoU": 71.66666666666667,
    "fwIoU": 71.66666666666667,
    "IoU-sky": 60.0,
    "BoundaryIoU-sky": 60.0,
    "min(IoU, B-Iou)-sky": 60.0,
    "IoU-road": 80.0,
    "BoundaryIoU-road": 80.0,
    "min(IoU, B-Iou)-road": 80.0,
    "IoU-tree": 75.0,
    "BoundaryIoU-tree": 75.0,
    "min(IoU, B-Iou)-tree": 75.0,
    "mACC": 83.33333333333334,
    "pACC": 83.33333333333334,
    "ACC-sky": 75.0,
    "ACC-road": 100.0,
    "ACC-tree": 75.0,
}


def encoded_pred_a(file_name):
    # PRED_A in COCO stuff format, one run-length encoded mask per label
    counts = ["022OO0202", "512101O", "223O0000"]
    return [
        {
            "file_name": file_name,
            "category_id": label,
            "segmentation": {"size": [4, 4], "counts": counts[label]},
        }
        for label in range(3)
    ]


def logits_for(pred, num_classes):
    pred = torch.tensor(pred)
    out = torch.zeros((num_classes,) + tuple(pred.shape))
    for c in range(num_classes):
        out[c][pred == c] = 1.0
    return out


@pytest.fixture
def make_dataset(tmp_path, request):
    names = []

    def make(gts, classes=("sky", "road", "tree"), ignore_label=255, id_map=None):
        name = "nanolize_semseg_{}_{}".format(request.node.name, len(names))
        records = []
        for key, gt in gts.items():
            gt_path = str(tmp_path / "gt_{}_{}.png".format(len(names), key))
            Image.fromarray(np.array(gt, dtype=np.uint8)).save(gt_path)
            records.append({"file_name": key + ".jpg", "sem_seg_file_name": gt_path})
        DatasetCatalog.register(name, lambda: records)
        names.append(name)
        meta = MetadataCatalog.get(name)
        meta.set(stuff_classes=list(classes), ignore_label=ignore_label)
        if id_map is not None:
            meta.set(stuff_dataset_id_to_contiguous_id=id_map)
        return name

    yield make
    for name in names:
        DatasetCatalog.remove(name)
        MetadataCatalog.remove(name)


def run(evaluator, pairs, num_classes=3):
    evaluator.reset()
    for file_name, pred in pairs:
        evaluator.process([{"file_name": file_name}], [{"sem_seg": logits_for(pred, num_classes)}])
    return evaluator.evaluate()


def assert_metrics(actual, expected):
    assert list(actual.keys()) == list(expected.keys())
    for key, value in expected.items():
        if isinstance(value, float) and math.isnan(value):
            assert math.isnan(actual[key]), key
        else:
            assert actual[key] == pytest.approx(value, abs=1e-9), key


def test_is_a_dataset_evaluator(make_dataset):
    name = make_dataset({"a": GT_A})
    evaluator = SemSegEvaluator(name, distributed=False)
    assert isinstance(evaluator, DatasetEvaluator)


def test_single_image_metrics(make_dataset):
    name = make_dataset({"a": GT_A})
    evaluator = SemSegEvaluator(name, distributed=False)
    results = run(evaluator, [("a.jpg", PRED_A)])
    assert list(results.keys()) == ["sem_seg"]
    assert_metrics(results["sem_seg"], EXPECTED_A)


def test_perfect_prediction_scores_100(make_dataset):
    name = make_dataset({"b": GT_B})
    evaluator = SemSegEvaluator(name, distributed=False)
    res = run(evaluator, [("b.jpg", GT_B)])["sem_seg"]
    for key in ("mIoU", "fwIoU", "mACC", "pACC"):
        assert res[key] == pytest.approx(100.0)
    for cls in ("sky", "road", "tree"):
        assert res["IoU-" + cls] == pytest.approx(100.0)
        assert res["ACC-" + cls] == pytest.approx(100.0)
        assert res["BoundaryIoU-" + cls] == pytest.approx(100.0)
        assert res["min(IoU, B-Iou)-" + cls] == pytest.approx(100.0)


def test_predictions_on_ignored_pixels_do_not_count(make_dataset):
    name = make_dataset({"a": GT_A})
    evaluator = SemSegEvaluator(name, distributed=False)
    other = [row[:] for row in PRED_A]
    # the four pixels whose ground truth is the ignore label get other classes
    other[2][2], other[2][3], other[3][2], other[3][3] = 1, 2, 0, 1
    res = run(evaluator, [("a.jpg", other)])["sem_seg"]
    for key in ("mIoU", "fwIoU", "IoU-sky", "IoU-road", "IoU-tree", "mACC", "pACC"):
        assert res[key] == pytest.approx(EXPECTED_A[key], abs=1e-9), key


def test_two_images_accumulate_and_reset_clears(make_dataset):
    name = make_dataset({"a": GT_A, "b": GT_B})
    evaluator = SemSegEvaluator(name, distributed=False)
    both = run(evaluator, [("a.jpg", PRED_A), ("b.jpg", PRED_B)])["sem_seg"]
    # sky: tp 3+2, gt 4+4, pred 4+2; road: tp 4+6, gt 4+8, pred 5+8; tree: tp 3+4, gt 4+4, pred 3+6
    assert both["IoU-sky"] == pytest.approx(100 * 5 / 9)
    assert both["IoU-road"] == pytest.approx(100 * 10 / 15)
    assert both["IoU-tree"] == pytest.approx(100 * 7 / 10)
    assert both["mIoU"] == pytest.approx(100 * (5 / 9 + 10 / 15 + 7 / 10) / 3)
    assert both["fwIoU"] == pytest.approx(100 * (8 * 5 / 9 + 12 * 10 / 15 + 8 * 7 / 10) / 28)
    assert both["ACC-sky"] == pytest.approx(100 * 5 / 8)
    assert both["ACC-road"] == pytest.approx(100 * 10 / 12)
    assert both["ACC-tree"] == pytest.approx(100 * 7 / 8)
    assert both["mACC"] == pytest.approx(100 * (5 / 8 + 10 / 12 + 7 / 8) / 3)
    assert both["pACC"] == pytest.approx(100 * 22 / 28)

    # after a reset only what is processed again counts
    again = run(evaluator, [("a.jpg", PRED_A)])["sem_seg"]
    assert_metrics(again, EXPECTED_A)


def test_evaluate_twice_gives_equal_results(make_dataset):
    name = make_dataset({"a": GT_A})
    evaluator = SemSegEvaluator(name, distributed=False)
    first = run(evaluator, [("a.jpg", PRED_A)])
    second = evaluator.evaluate()
    assert_metrics(second["sem_seg"], EXPECTED_A)
    assert_metrics(first["sem_seg"], EXPECTED_A)


def test_batch_of_two_inputs_in_one_process_call(make_dataset):
    name = make_dataset({"a": GT_A, "b": GT_B})
    evaluator = SemSegEvaluator(name, distributed=False)
    evaluator.reset()
    evaluator.process(
        [{"file_name": "a.jpg"}, {"file_name": "b.jpg"}],
        [{"sem_seg": logits_for(PRED_A, 3)}, {"sem_seg": logits_for(PRED_B, 3)}],
    )
    res = evaluator.evaluate()["sem_seg"]
    assert res["pACC"] == pytest.approx(100 * 22 / 28)
    assert res["IoU-road"] == pytest.approx(100 * 10 / 15)


def test_distributed_default_in_one_process_equals_local(make_dataset):
    name = make_dataset({"a": GT_A})
    evaluator = SemSegEvaluator(name)
    results = run(evaluator, [("a.jpg", PRED_A)])
    assert_metrics(results["sem_seg"], EXPECTED_A)


def test_class_without_ground_truth_is_nan_and_left_out_of_means(make_dataset):
    gt = [[0, 0], [1, 1]]
    name = make_dataset({"c": gt})
    evaluator = SemSegEvaluator(name, distributed=False)
    res = run(evaluator, [("c.jpg", [[0, 2], [1, 1]])])["sem_seg"]
    assert res["IoU-sky"] == pytest.approx(50.0)
    assert res["IoU-road"] == pytest.approx(100.0)
    assert math.isnan(res["IoU-tree"])
    assert math.isnan(res["ACC-tree"])
    assert res["ACC-sky"] == pytest.approx(50.0)
    assert res["ACC-road"] == pytest.approx(100.0)
    assert res["mIoU"] == pytest.approx(75.0)
    assert res["mACC"] == pytest.approx(75.0)
    assert res["fwIoU"] == pytest.approx(75.0)
    assert res["pACC"] == pytest.approx(75.0)


# values observed on the original for the 8x8 case below
BOUNDARY_LEFT = 100 * 39 / 44
BOUNDARY_RIGHT = 100 * 20 / 25


def test_boundary_iou_differs_from_iou_on_larger_image(make_dataset):
    # 8x8 image: left half class 0, right half class 1
    gt = [[0] * 4 + [1] * 4 for _ in range(8)]
    pred = [row[:] for row in gt]
    # one wrong pixel in the interior of the class 1 region
    pred[3][6] = 0
    name = make_dataset({"d": gt}, classes=("left", "right"))
    evaluator = SemSegEvaluator(name, distributed=False)
    res = run(evaluator, [("d.jpg", pred)], num_classes=2)["sem_seg"]
    assert res["IoU-left"] == pytest.approx(100 * 32 / 33)
    assert res["IoU-right"] == pytest.approx(100 * 31 / 32)
    assert res["BoundaryIoU-left"] == pytest.approx(BOUNDARY_LEFT)
    assert res["BoundaryIoU-right"] == pytest.approx(BOUNDARY_RIGHT)
    assert res["min(IoU, B-Iou)-left"] == pytest.approx(min(100 * 32 / 33, BOUNDARY_LEFT))
    assert res["min(IoU, B-Iou)-right"] == pytest.approx(min(100 * 31 / 32, BOUNDARY_RIGHT))


def test_output_dir_gets_predictions_json_and_metrics_file(make_dataset, tmp_path):
    name = make_dataset({"a": GT_A})
    out_dir = tmp_path / "nested" / "out"
    evaluator = SemSegEvaluator(name, distributed=False, output_dir=str(out_dir))
    results = run(evaluator, [("a.jpg", PRED_A)])
    assert sorted(os.listdir(str(out_dir))) == [
        "sem_seg_evaluation.pth",
        "sem_seg_predictions.json",
    ]
    with open(str(out_dir / "sem_seg_predictions.json"), "r", encoding="utf-8") as f:
        predictions = json.load(f)
    assert predictions == encoded_pred_a("a.jpg")
    saved = torch.load(str(out_dir / "sem_seg_evaluation.pth"))
    assert_metrics(saved, EXPECTED_A)
    assert_metrics(results["sem_seg"], EXPECTED_A)


def test_predictions_json_holds_every_processed_image(make_dataset, tmp_path):
    name = make_dataset({"a": GT_A, "b": GT_B})
    out_dir = tmp_path / "out"
    evaluator = SemSegEvaluator(name, distributed=False, output_dir=str(out_dir))
    run(evaluator, [("a.jpg", PRED_A), ("b.jpg", PRED_B)])
    with open(str(out_dir / "sem_seg_predictions.json"), "r", encoding="utf-8") as f:
        predictions = json.load(f)
    assert [(p["file_name"], p["category_id"]) for p in predictions] == [
        ("a.jpg", 0),
        ("a.jpg", 1),
        ("a.jpg", 2),
        ("b.jpg", 0),
        ("b.jpg", 1),
        ("b.jpg", 2),
    ]
    assert all(p["segmentation"]["size"] == [4, 4] for p in predictions)


def test_encode_json_sem_seg_one_entry_per_label_present(make_dataset):
    name = make_dataset({"a": GT_A})
    evaluator = SemSegEvaluator(name, distributed=False)
    encoded = evaluator.encode_json_sem_seg(np.array(PRED_A), "zz.png")
    assert encoded == encoded_pred_a("zz.png")
    assert all(isinstance(e["segmentation"]["counts"], str) for e in encoded)
    assert all(isinstance(e["category_id"], int) for e in encoded)
    json.dumps(encoded)

    only_one = evaluator.encode_json_sem_seg(np.full((2, 3), 2), "one.png")
    assert [(e["file_name"], e["category_id"], e["segmentation"]["size"]) for e in only_one] == [
        ("one.png", 2, [2, 3])
    ]


def test_encode_json_sem_seg_maps_contiguous_ids_to_dataset_ids(make_dataset):
    name = make_dataset({"a": GT_A}, id_map={92: 0, 7: 1, 150: 2})
    evaluator = SemSegEvaluator(name, distributed=False)
    encoded = evaluator.encode_json_sem_seg(np.array(PRED_A), "a.jpg")
    assert [e["category_id"] for e in encoded] == [92, 7, 150]
    assert [e["segmentation"]["counts"] for e in encoded] == ["022OO0202", "512101O", "223O0000"]


def test_encode_json_sem_seg_rejects_label_missing_from_mapping(make_dataset):
    name = make_dataset({"a": GT_A}, id_map={92: 0, 7: 1, 150: 2})
    evaluator = SemSegEvaluator(name, distributed=False)
    with pytest.raises(AssertionError) as info:
        evaluator.encode_json_sem_seg(np.array([[0, 5]]), "a.jpg")
    assert "Label 5 is not in the metadata info for {}".format(name) in str(info.value)


def test_process_with_mapping_writes_dataset_ids(make_dataset, tmp_path):
    name = make_dataset({"a": GT_A}, id_map={92: 0, 7: 1, 150: 2})
    out_dir = tmp_path / "out"
    evaluator = SemSegEvaluator(name, distributed=False, output_dir=str(out_dir))
    results = run(evaluator, [("a.jpg", PRED_A)])
    assert_metrics(results["sem_seg"], EXPECTED_A)
    with open(str(out_dir / "sem_seg_predictions.json"), "r", encoding="utf-8") as f:
        predictions = json.load(f)
    assert [p["category_id"] for p in predictions] == [92, 7, 150]


def test_num_classes_argument_must_match_metadata(make_dataset):
    name = make_dataset({"a": GT_A})
    with pytest.raises(AssertionError) as info:
        SemSegEvaluator(name, distributed=False, num_classes=4)
    assert "3 != 4" in str(info.value)

    evaluator = SemSegEvaluator(name, distributed=False, num_classes=3)
    assert_metrics(run(evaluator, [("a.jpg", PRED_A)])["sem_seg"], EXPECTED_A)


def test_ignore_label_argument_overrides_metadata(make_dataset):
    name = make_dataset({"a": GT_A}, ignore_label=254)
    # metadata's label 254 does not occur: with the argument, 255 is ignored
    evaluator = SemSegEvaluator(name, distributed=False, ignore_label=255)
    assert_metrics(run(evaluator, [("a.jpg", PRED_A)])["sem_seg"], EXPECTED_A)


def test_metadata_ignore_label_is_used(make_dataset):
    gt = [[0, 0, 7, 7], [1, 1, 1, 1]]
    pred = [[0, 1, 0, 1], [1, 1, 1, 0]]
    name = make_dataset({"e": gt}, classes=("sky", "road"), ignore_label=7)
    evaluator = SemSegEvaluator(name, distributed=False)
    res = run(evaluator, [("e.jpg", pred)], num_classes=2)["sem_seg"]
    # sky: tp 1, gt 2, pred 2 -> 1/3; road: tp 3, gt 4, pred 4 -> 3/5
    assert res["IoU-sky"] == pytest.approx(100 / 3)
    assert res["IoU-road"] == pytest.approx(60.0)
    assert res["pACC"] == pytest.approx(100 * 4 / 6)
    assert res["ACC-sky"] == pytest.approx(50.0)
    assert res["ACC-road"] == pytest.approx(75.0)


def test_custom_loading_function_supplies_ground_truth(make_dataset):
    name = make_dataset({"a": GT_B})
    calls = []

    def loader(filename, dtype=None):
        calls.append((os.path.basename(filename), dtype))
        return np.array(GT_A, dtype=dtype)

    evaluator = SemSegEvaluator(name, distributed=False, sem_seg_loading_fn=loader)
    results = run(evaluator, [("a.jpg", PRED_A)])
    assert calls == [("gt_0_a.png", int)]
    assert_metrics(results["sem_seg"], EXPECTED_A)


def test_process_rejects_file_name_outside_dataset(make_dataset):
    name = make_dataset({"a": GT_A})
    evaluator = SemSegEvaluator(name, distributed=False)
    evaluator.reset()
    with pytest.raises(KeyError):
        evaluator.process([{"file_name": "missing.jpg"}], [{"sem_seg": logits_for(PRED_A, 3)}])


def test_empty_batch_processes_nothing(make_dataset, tmp_path):
    name = make_dataset({"a": GT_A})
    out_dir = tmp_path / "out"
    evaluator = SemSegEvaluator(name, distributed=False, output_dir=str(out_dir))
    evaluator.reset()
    evaluator.process([], [])
    evaluator.process([{"file_name": "a.jpg"}], [{"sem_seg": logits_for(PRED_A, 3)}])
    results = evaluator.evaluate()
    assert_metrics(results["sem_seg"], EXPECTED_A)
    with open(str(out_dir / "sem_seg_predictions.json"), "r", encoding="utf-8") as f:
        assert len(json.load(f)) == 3
