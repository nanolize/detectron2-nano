"""Scenarios for the COCO evaluators: one input each, nothing asserted."""
import contextlib
import io
import json
import os

import torch
from pycocotools.coco import COCO

from detectron2.data import MetadataCatalog
from detectron2.evaluation import COCOEvaluator, RotatedCOCOEvaluator
from detectron2.evaluation.fast_eval_api import COCOeval_opt
from detectron2.structures import Boxes, Instances, RotatedBoxes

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


ANNS = [
    ann(1, 1, 3, [10, 10, 20, 20]),
    ann(2, 1, 7, [50, 50, 50, 50]),
    ann(3, 2, 3, [20, 20, 120, 120]),
]
ROTATED_ANNS = [ann(1, 1, 3, [50, 50, 40, 10, 0]), ann(2, 1, 7, [120, 120, 30, 30, 0])]


def register(tmp_path, tag, anns, mapped=True):
    name = "nlz_scn_" + tag
    path = os.path.join(str(tmp_path), "gt.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"images": IMAGES, "categories": CATS, "annotations": anns}, f)
    metadata = MetadataCatalog.get(name)
    if mapped:
        metadata.set(
            json_file=path,
            thing_classes=["cat", "dog"],
            thing_dataset_id_to_contiguous_id={3: 0, 7: 1},
        )
    else:
        metadata.set(json_file=path)
    return name


def inst(boxes, scores, classes):
    return Instances(
        (200, 200),
        pred_boxes=Boxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)),
        scores=torch.tensor(scores, dtype=torch.float32),
        pred_classes=torch.tensor(classes, dtype=torch.int64),
    )


def rotated(boxes, scores, classes):
    return Instances(
        (200, 200),
        pred_boxes=RotatedBoxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5)),
        scores=torch.tensor(scores, dtype=torch.float32),
        pred_classes=torch.tensor(classes, dtype=torch.int64),
    )


def run(evaluator, **kwargs):
    # the COCO API prints its timings: keep them out of what the scenario shows
    with contextlib.redirect_stdout(io.StringIO()):
        results = evaluator.evaluate(**kwargs)
    return [
        [task, [[key, round(value, 3)] for key, value in metrics.items()]]
        for task, metrics in results.items()
    ]


def scenario_two_detections_one_wrong_class(tmp_path):
    evaluator = COCOEvaluator(register(tmp_path, "wrong_class", ANNS), distributed=False)
    evaluator.reset()
    evaluator.process(
        [{"image_id": 1}],
        [{"instances": inst([[10, 10, 30, 30], [50, 50, 100, 100]], [0.75, 0.5], [0, 0])}],
    )
    return run(evaluator)


def scenario_duplicate_detections_of_one_object(tmp_path):
    evaluator = COCOEvaluator(register(tmp_path, "duplicates", ANNS), distributed=False)
    evaluator.reset()
    evaluator.process(
        [{"image_id": 2}],
        [{"instances": inst([[20, 20, 140, 140], [22, 20, 140, 140]], [0.5, 0.75], [0, 0])}],
    )
    return run(evaluator)


def scenario_official_implementation_shifted_boxes(tmp_path):
    name = register(tmp_path, "official_shifted", ANNS)
    evaluator = COCOEvaluator(name, distributed=False, use_fast_impl=False)
    evaluator.reset()
    evaluator.process(
        [{"image_id": 1}, {"image_id": 2}],
        [
            {"instances": inst([[12, 10, 32, 30], [50, 50, 100, 90]], [0.75, 0.5], [0, 1])},
            {"instances": inst([[30, 20, 140, 140]], [0.25], [0])},
        ],
    )
    return run(evaluator)


def scenario_img_ids_of_an_image_without_predictions(tmp_path):
    evaluator = COCOEvaluator(register(tmp_path, "img_ids", ANNS), distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": inst([[10, 10, 30, 30]], [0.75], [0])}])
    return run(evaluator, img_ids=[2])


def scenario_evaluate_right_after_reset(tmp_path):
    evaluator = COCOEvaluator(register(tmp_path, "after_reset", ANNS), distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": inst([[10, 10, 30, 30]], [0.75], [0])}])
    evaluator.reset()
    return run(evaluator)


def scenario_outputs_without_instances_or_proposals(tmp_path):
    evaluator = COCOEvaluator(register(tmp_path, "no_keys", ANNS), distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}, {"image_id": 2}], [{}, {}])
    return run(evaluator)


def scenario_predicted_class_not_in_ground_truth_categories(tmp_path):
    name = register(tmp_path, "class_not_in_gt", ANNS, mapped=False)
    evaluator = COCOEvaluator(name, ("bbox",), distributed=False)
    evaluator.reset()
    # dataset ids are used as they are: 5 is no category of the ground truth
    evaluator.process(
        [{"image_id": 1}],
        [{"instances": inst([[10, 10, 30, 30], [50, 50, 100, 100]], [0.75, 0.5], [3, 5])}],
    )
    return run(evaluator)


def scenario_predicted_class_far_outside_the_dataset(tmp_path):
    evaluator = COCOEvaluator(register(tmp_path, "class_80", ANNS), distributed=False)
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": inst([[10, 10, 30, 30]], [0.5], [80])}])
    return run(evaluator)


def scenario_tasks_with_an_unknown_name(tmp_path):
    evaluator = COCOEvaluator(
        register(tmp_path, "tasks_two", ANNS), ("bbox", "nope"), distributed=False
    )
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": inst([[10, 10, 30, 30]], [0.5], [0])}])
    return run(evaluator)


def scenario_dataset_name_without_json_file_and_output_dir():
    return COCOEvaluator("nlz_scn_never_registered")


def scenario_rotated_instances_to_json_three_boxes(tmp_path):
    evaluator = RotatedCOCOEvaluator(
        register(tmp_path, "rot_json", ROTATED_ANNS), distributed=False
    )
    boxes = [[50, 50, 40, 10, 30.5], [1, 2, 3, 4, -5], [0, 0, 0, 0, 720]]
    return evaluator.instances_to_json(rotated(boxes, [0.5, 0.25, 0.125], [1, 0, 1]), 12)


def scenario_rotated_instances_to_json_upright_boxes(tmp_path):
    evaluator = RotatedCOCOEvaluator(
        register(tmp_path, "rot_json_xyxy", ROTATED_ANNS), distributed=False
    )
    boxes = [[10, 20, 30, 60], [0, 0, 0, 0]]
    return evaluator.instances_to_json(inst(boxes, [0.5, 0.25], [1, 0]), "image-a")


def scenario_rotated_boxes_turned_by_30_degrees(tmp_path):
    evaluator = RotatedCOCOEvaluator(
        register(tmp_path, "rot_30", ROTATED_ANNS), distributed=False
    )
    evaluator.reset()
    evaluator.process(
        [{"image_id": 1}],
        [{"instances": rotated([[50, 50, 40, 10, 30], [120, 120, 30, 30, 30]], [0.75, 0.5], [0, 1])}],
    )
    return run(evaluator)


def scenario_rotated_outputs_without_instances(tmp_path):
    evaluator = RotatedCOCOEvaluator(
        register(tmp_path, "rot_nothing", ROTATED_ANNS), distributed=False
    )
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{}])
    return run(evaluator)


def scenario_rotated_keypoints_task_requested(tmp_path):
    evaluator = RotatedCOCOEvaluator(
        register(tmp_path, "rot_kpt", ROTATED_ANNS), ("bbox", "keypoints"), distributed=False
    )
    evaluator.reset()
    evaluator.process([{"image_id": 1}], [{"instances": rotated([[50, 50, 40, 10, 0]], [0.5], [0])}])
    return run(evaluator)


def fast_eval(tmp_path, detections):
    path = os.path.join(str(tmp_path), "gt.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"images": IMAGES, "categories": CATS, "annotations": ANNS}, f)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(path)
        dt = gt.loadRes(detections)
    return COCOeval_opt(gt, dt, "bbox")


def scenario_fast_eval_stats_of_overlapping_detections(tmp_path):
    fast = fast_eval(
        tmp_path,
        [
            {"image_id": 1, "category_id": 3, "bbox": [12, 10, 20, 20], "score": 0.9},
            {"image_id": 1, "category_id": 3, "bbox": [10, 10, 20, 20], "score": 0.4},
            {"image_id": 1, "category_id": 7, "bbox": [50, 50, 50, 35], "score": 0.8},
            {"image_id": 2, "category_id": 3, "bbox": [20, 30, 120, 110], "score": 0.95},
            {"image_id": 2, "category_id": 7, "bbox": [20, 20, 120, 120], "score": 0.6},
        ],
    )
    with contextlib.redirect_stdout(io.StringIO()):
        fast.evaluate()
        fast.accumulate()
        fast.summarize()
    return {
        "stats": [round(float(v), 4) for v in fast.stats],
        "counts": [int(c) for c in fast.eval["counts"]],
        "recall": [[round(float(v), 4) for v in row] for row in fast.eval["recall"][:, :, 0, 2]],
    }


def scenario_fast_eval_accumulate_without_evaluate(tmp_path):
    fast = fast_eval(
        tmp_path, [{"image_id": 1, "category_id": 3, "bbox": [10, 10, 20, 20], "score": 0.9}]
    )
    fast.accumulate()
