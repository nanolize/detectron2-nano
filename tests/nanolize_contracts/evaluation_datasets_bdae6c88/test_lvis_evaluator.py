import json

import pytest
import torch

from detectron2.data import MetadataCatalog
from detectron2.evaluation import DatasetEvaluator, LVISEvaluator
from detectron2.structures import Boxes, Instances

# boxes are x, y, width, height
ANNOTATIONS = [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 40.0, 40.0], "area": 1600.0},
    {"id": 2, "image_id": 1, "category_id": 2, "bbox": [60.0, 60.0, 30.0, 30.0], "area": 900.0},
    {"id": 3, "image_id": 2, "category_id": 1, "bbox": [5.0, 5.0, 50.0, 50.0], "area": 2500.0},
]


@pytest.fixture
def dataset(tmp_path, request):
    annotations = []
    for a in ANNOTATIONS:
        x, y, w, h = a["bbox"]
        polygon = [x, y, x + w, y, x + w, y + h, x, y + h]
        annotations.append(dict(a, segmentation=[polygon]))
    data = {
        "images": [
            {
                "id": i,
                "width": 100,
                "height": 100,
                "neg_category_ids": [],
                "not_exhaustive_category_ids": [],
            }
            for i in (1, 2)
        ],
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "cat", "frequency": "f", "synset": "cat.n.01"},
            {"id": 2, "name": "dog", "frequency": "c", "synset": "dog.n.01"},
        ],
    }
    json_file = tmp_path / "lvis.json"
    json_file.write_text(json.dumps(data), encoding="utf-8")
    name = "nanolize_lvis_{}".format(request.node.name)
    MetadataCatalog.get(name).set(json_file=str(json_file), thing_classes=["cat", "dog"])
    yield name
    MetadataCatalog.remove(name)


def instances(dets):
    """dets: list of (box xyxy, score, 0-based class)"""
    return Instances(
        (100, 100),
        pred_boxes=Boxes(torch.tensor([d[0] for d in dets], dtype=torch.float32).reshape(-1, 4)),
        scores=torch.tensor([d[1] for d in dets], dtype=torch.float32),
        pred_classes=torch.tensor([d[2] for d in dets], dtype=torch.int64),
    )


PERFECT = {
    1: [((10.0, 10.0, 50.0, 50.0), 0.9, 0), ((60.0, 60.0, 90.0, 90.0), 0.8, 1)],
    2: [((5.0, 5.0, 55.0, 55.0), 0.7, 0)],
}


def feed(evaluator, per_image):
    for image_id, dets in per_image.items():
        evaluator.process([{"image_id": image_id}], [{"instances": instances(dets)}])


def test_is_a_dataset_evaluator(dataset):
    assert isinstance(LVISEvaluator(dataset, distributed=False), DatasetEvaluator)


def test_no_predictions_gives_empty_result(dataset):
    evaluator = LVISEvaluator(dataset, distributed=False)
    evaluator.reset()
    assert evaluator.evaluate() == {}


def test_reset_drops_processed_predictions(dataset, tmp_path):
    out = tmp_path / "out"
    evaluator = LVISEvaluator(dataset, distributed=False, output_dir=str(out))
    evaluator.reset()
    feed(evaluator, PERFECT)
    evaluator.reset()
    assert evaluator.evaluate() == {}
    # nothing is written when there is nothing to evaluate
    assert not out.exists()


def test_default_distributed_without_predictions_gives_empty_result(dataset):
    evaluator = LVISEvaluator(dataset)
    evaluator.reset()
    evaluator.process([], [])
    assert evaluator.evaluate() == {}
