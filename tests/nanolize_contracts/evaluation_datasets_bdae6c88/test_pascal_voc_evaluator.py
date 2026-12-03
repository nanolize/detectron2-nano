import os

import pytest
import torch

from detectron2.data import MetadataCatalog
from detectron2.evaluation import DatasetEvaluator, PascalVOCDetectionEvaluator
from detectron2.structures import Boxes, Instances

OBJECT_XML = """  <object>
    <name>{name}</name>
    <pose>Unspecified</pose>
    <truncated>0</truncated>
    <difficult>{difficult}</difficult>
    <bndbox>
      <xmin>{xmin}</xmin>
      <ymin>{ymin}</ymin>
      <xmax>{xmax}</xmax>
      <ymax>{ymax}</ymax>
    </bndbox>
  </object>
"""

# image id -> objects (class name, 1-based box as the xml stores it, difficult)
TWO_IMAGES = {
    "img1": [
        ("cat", (10, 10, 50, 50), 0),
        ("cat", (60, 60, 100, 100), 0),
        ("dog", (20, 20, 80, 80), 0),
    ],
    "img2": [("dog", (1, 1, 40, 40), 0)],
}


@pytest.fixture
def make_voc(tmp_path, request):
    names = []

    def make(images, year=2007, classes=("cat", "dog"), split="val"):
        name = "nanolize_voc_{}_{}".format(request.node.name, len(names))
        root = tmp_path / "voc{}".format(len(names))
        (root / "Annotations").mkdir(parents=True)
        (root / "ImageSets" / "Main").mkdir(parents=True)
        for image_id, objects in images.items():
            body = "".join(
                OBJECT_XML.format(
                    name=cls, difficult=difficult, xmin=b[0], ymin=b[1], xmax=b[2], ymax=b[3]
                )
                for cls, b, difficult in objects
            )
            xml = "<annotation>\n  <filename>{}.jpg</filename>\n{}</annotation>\n".format(
                image_id, body
            )
            (root / "Annotations" / (image_id + ".xml")).write_text(xml, encoding="utf-8")
        (root / "ImageSets" / "Main" / (split + ".txt")).write_text(
            "".join(image_id + "\n" for image_id in images), encoding="utf-8"
        )
        MetadataCatalog.get(name).set(
            dirname=str(root), split=split, year=year, thing_classes=list(classes)
        )
        names.append(name)
        return name

    yield make
    for name in names:
        MetadataCatalog.remove(name)


def instances(dets):
    """dets: list of (0-based box xyxy, score, class index)"""
    boxes = torch.tensor([d[0] for d in dets], dtype=torch.float32).reshape(-1, 4)
    return Instances(
        (300, 300),
        pred_boxes=Boxes(boxes),
        scores=torch.tensor([d[1] for d in dets], dtype=torch.float32),
        pred_classes=torch.tensor([d[2] for d in dets], dtype=torch.int64),
    )


def feed(evaluator, per_image):
    for image_id, dets in per_image.items():
        evaluator.process([{"image_id": image_id}], [{"instances": instances(dets)}])


def box0(b):
    # the evaluator adds 1 to xmin and ymin: give the 0-based box of an xml box
    return (b[0] - 1, b[1] - 1, b[2], b[3])


PERFECT = {
    "img1": [
        (box0((10, 10, 50, 50)), 0.9, 0),
        (box0((60, 60, 100, 100)), 0.8, 0),
        (box0((20, 20, 80, 80)), 0.95, 1),
    ],
    "img2": [(box0((1, 1, 40, 40)), 0.6, 1)],
}

# cat: a hit, then a false positive, then a hit; dog: all hits
MIXED = {
    "img1": [
        (box0((10, 10, 50, 50)), 0.9, 0),
        ((199, 199, 250, 250), 0.8, 0),
        (box0((60, 60, 100, 100)), 0.7, 0),
        (box0((20, 20, 80, 80)), 0.95, 1),
    ],
    "img2": [(box0((1, 1, 40, 40)), 0.6, 1)],
}


def assert_bbox(results, ap, ap50, ap75):
    assert list(results.keys()) == ["bbox"]
    assert sorted(results["bbox"].keys()) == ["AP", "AP50", "AP75"]
    assert results["bbox"]["AP"] == pytest.approx(ap, abs=1e-9)
    assert results["bbox"]["AP50"] == pytest.approx(ap50, abs=1e-9)
    assert results["bbox"]["AP75"] == pytest.approx(ap75, abs=1e-9)


def test_is_a_dataset_evaluator(make_voc):
    evaluator = PascalVOCDetectionEvaluator(make_voc(TWO_IMAGES))
    assert isinstance(evaluator, DatasetEvaluator)


@pytest.mark.parametrize("year", [2007, 2012])
def test_perfect_detections_score_100(make_voc, year):
    evaluator = PascalVOCDetectionEvaluator(make_voc(TWO_IMAGES, year=year))
    evaluator.reset()
    feed(evaluator, PERFECT)
    assert_bbox(evaluator.evaluate(), 100.0, 100.0, 100.0)


def test_2007_uses_eleven_point_metric(make_voc):
    evaluator = PascalVOCDetectionEvaluator(make_voc(TWO_IMAGES, year=2007))
    evaluator.reset()
    feed(evaluator, MIXED)
    # cat: recall [.5, .5, 1], precision [1, 1/2, 2/3] -> (6 * 1 + 5 * 2/3) / 11
    cat = 100 * (6 + 5 * 2 / 3) / 11
    expected = (cat + 100.0) / 2
    assert_bbox(evaluator.evaluate(), expected, expected, expected)


def test_2012_uses_area_under_curve(make_voc):
    evaluator = PascalVOCDetectionEvaluator(make_voc(TWO_IMAGES, year=2012))
    evaluator.reset()
    feed(evaluator, MIXED)
    # cat: .5 * 1 + .5 * 2/3
    cat = 100 * (0.5 + 0.5 * 2 / 3)
    expected = (cat + 100.0) / 2
    assert_bbox(evaluator.evaluate(), expected, expected, expected)


def test_year_outside_2007_and_2012_is_rejected(make_voc):
    name = make_voc(TWO_IMAGES, year=2010)
    with pytest.raises(AssertionError):
        PascalVOCDetectionEvaluator(name)


def test_nothing_processed_scores_zero(make_voc):
    evaluator = PascalVOCDetectionEvaluator(make_voc(TWO_IMAGES))
    evaluator.reset()
    assert_bbox(evaluator.evaluate(), 0.0, 0.0, 0.0)


def test_class_without_detections_scores_zero_and_halves_the_mean(make_voc):
    evaluator = PascalVOCDetectionEvaluator(make_voc(TWO_IMAGES))
    evaluator.reset()
    feed(evaluator, {"img1": [d for d in PERFECT["img1"] if d[2] == 0]})
    assert_bbox(evaluator.evaluate(), 50.0, 50.0, 50.0)


def test_reset_drops_earlier_detections(make_voc):
    evaluator = PascalVOCDetectionEvaluator(make_voc(TWO_IMAGES))
    evaluator.reset()
    feed(evaluator, PERFECT)
    assert_bbox(evaluator.evaluate(), 100.0, 100.0, 100.0)
    evaluator.reset()
    assert_bbox(evaluator.evaluate(), 0.0, 0.0, 0.0)
    feed(evaluator, {"img1": [d for d in PERFECT["img1"] if d[2] == 0]})
    assert_bbox(evaluator.evaluate(), 50.0, 50.0, 50.0)


def test_evaluate_twice_and_processing_more_in_between(make_voc):
    evaluator = PascalVOCDetectionEvaluator(make_voc(TWO_IMAGES))
    evaluator.reset()
    feed(evaluator, {"img1": PERFECT["img1"]})
    # dog: one of two ground truths found, at precision 1 -> 6 of 11 points
    first = evaluator.evaluate()
    expected = (100.0 + 100 * 6 / 11) / 2
    assert_bbox(first, expected, expected, expected)
    assert_bbox(evaluator.evaluate(), expected, expected, expected)
    feed(evaluator, {"img2": PERFECT["img2"]})
    assert_bbox(evaluator.evaluate(), 100.0, 100.0, 100.0)


def test_overlap_decides_which_thresholds_count(make_voc):
    images = {"img1": [("cat", (1, 1, 100, 100), 0)]}
    evaluator = PascalVOCDetectionEvaluator(make_voc(images, classes=("cat",)))
    evaluator.reset()
    # intersection over union 7200 / 10000: counts for 0.50 ... 0.70, not above
    feed(evaluator, {"img1": [(box0((1, 1, 100, 72)), 0.9, 0)]})
    assert_bbox(evaluator.evaluate(), 50.0, 100.0, 0.0)


def test_overlap_equal_to_threshold_does_not_count(make_voc):
    images = {"img1": [("cat", (1, 1, 100, 100), 0)]}
    evaluator = PascalVOCDetectionEvaluator(make_voc(images, classes=("cat",)))
    evaluator.reset()
    # intersection over union exactly 0.5
    feed(evaluator, {"img1": [(box0((1, 1, 100, 50)), 0.9, 0)]})
    assert_bbox(evaluator.evaluate(), 0.0, 0.0, 0.0)


def test_overlap_just_above_half_counts_at_50_only(make_voc):
    images = {"img1": [("cat", (1, 1, 100, 100), 0)]}
    evaluator = PascalVOCDetectionEvaluator(make_voc(images, classes=("cat",)))
    evaluator.reset()
    feed(evaluator, {"img1": [(box0((1, 1, 100, 51)), 0.9, 0)]})
    assert_bbox(evaluator.evaluate(), 10.0, 100.0, 0.0)


def test_second_detection_of_one_object_is_a_false_positive(make_voc):
    images = {"img1": [("cat", (10, 10, 50, 50), 0), ("cat", (60, 60, 100, 100), 0)]}
    evaluator = PascalVOCDetectionEvaluator(make_voc(images, classes=("cat",)))
    evaluator.reset()
    feed(
        evaluator,
        {
            "img1": [
                (box0((10, 10, 50, 50)), 0.9, 0),
                (box0((10, 10, 50, 50)), 0.8, 0),
                (box0((60, 60, 100, 100)), 0.7, 0),
            ]
        },
    )
    expected = 100 * (6 + 5 * 2 / 3) / 11
    assert_bbox(evaluator.evaluate(), expected, expected, expected)


def test_detections_are_ranked_by_score_not_by_order(make_voc):
    images = {"img1": [("cat", (10, 10, 50, 50), 0), ("cat", (60, 60, 100, 100), 0)]}
    evaluator = PascalVOCDetectionEvaluator(make_voc(images, classes=("cat",)))
    evaluator.reset()
    # the false positive has the lowest score although it is given first
    feed(
        evaluator,
        {
            "img1": [
                ((199, 199, 250, 250), 0.1, 0),
                (box0((10, 10, 50, 50)), 0.9, 0),
                (box0((60, 60, 100, 100)), 0.7, 0),
            ]
        },
    )
    assert_bbox(evaluator.evaluate(), 100.0, 100.0, 100.0)


def test_difficult_object_is_neither_required_nor_penalized(make_voc):
    images = {"img1": [("cat", (10, 10, 50, 50), 1), ("cat", (60, 60, 100, 100), 0)]}
    evaluator = PascalVOCDetectionEvaluator(make_voc(images, classes=("cat",)))
    evaluator.reset()
    feed(
        evaluator,
        {
            "img1": [
                (box0((10, 10, 50, 50)), 0.9, 0),
                (box0((60, 60, 100, 100)), 0.8, 0),
            ]
        },
    )
    assert_bbox(evaluator.evaluate(), 100.0, 100.0, 100.0)

    # without the detection of the difficult object the score is the same
    evaluator.reset()
    feed(evaluator, {"img1": [(box0((60, 60, 100, 100)), 0.8, 0)]})
    assert_bbox(evaluator.evaluate(), 100.0, 100.0, 100.0)


def test_box_is_shifted_by_one_before_matching(make_voc):
    # xml box (2, 2, 3, 3); a detection at the same numbers, taken as 0-based,
    # becomes (3, 3, 3, 3): overlap 1 / 4
    images = {"img1": [("cat", (2, 2, 3, 3), 0)]}
    evaluator = PascalVOCDetectionEvaluator(make_voc(images, classes=("cat",)))
    evaluator.reset()
    feed(evaluator, {"img1": [((2, 2, 3, 3), 0.9, 0)]})
    assert_bbox(evaluator.evaluate(), 0.0, 0.0, 0.0)
    evaluator.reset()
    feed(evaluator, {"img1": [((1, 1, 3, 3), 0.9, 0)]})
    assert_bbox(evaluator.evaluate(), 100.0, 100.0, 100.0)


def test_batch_of_two_images_in_one_process_call(make_voc):
    evaluator = PascalVOCDetectionEvaluator(make_voc(TWO_IMAGES, year=2012))
    evaluator.reset()
    evaluator.process(
        [{"image_id": "img1"}, {"image_id": "img2"}],
        [{"instances": instances(MIXED["img1"])}, {"instances": instances(MIXED["img2"])}],
    )
    expected = (100 * (0.5 + 0.5 * 2 / 3) + 100.0) / 2
    assert_bbox(evaluator.evaluate(), expected, expected, expected)


def test_image_without_instances_adds_nothing(make_voc):
    evaluator = PascalVOCDetectionEvaluator(make_voc(TWO_IMAGES))
    evaluator.reset()
    feed(evaluator, {"img2": []})
    feed(evaluator, PERFECT)
    assert_bbox(evaluator.evaluate(), 100.0, 100.0, 100.0)


def test_evaluation_leaves_dataset_directory_unchanged(make_voc, tmp_path):
    name = make_voc(TWO_IMAGES)
    evaluator = PascalVOCDetectionEvaluator(name)
    evaluator.reset()
    feed(evaluator, PERFECT)
    evaluator.evaluate()
    found = sorted(
        os.path.relpath(os.path.join(d, f), str(tmp_path)).replace(os.sep, "/")
        for d, _, files in os.walk(str(tmp_path))
        for f in files
    )
    assert found == [
        "voc0/Annotations/img1.xml",
        "voc0/Annotations/img2.xml",
        "voc0/ImageSets/Main/val.txt",
    ]
