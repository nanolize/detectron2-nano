"""GeneralizedRCNNWithTTA applied to a small, randomly initialized GeneralizedRCNN on the CPU.

The weights are random, so the tests compare the wrapper with the wrapped model itself and
with other ways of giving the same input, and pin no detection value of the random model.
"""
import numpy as np
import pytest
import torch
from PIL import Image

from detectron2.config import get_cfg
from detectron2.modeling import (
    DatasetMapperTTA,
    GeneralizedRCNN,
    GeneralizedRCNNWithTTA,
    build_model,
)
from detectron2.modeling import test_time_augmentation as tta_module
from detectron2.structures import Boxes, Instances

HEIGHT, WIDTH = 48, 64
NUM_CLASSES = 3
MAX_DETECTIONS = 7


def make_cfg(*extra):
    cfg = get_cfg()
    options = [
        "MODEL.DEVICE", "cpu",
        "MODEL.MASK_ON", True,
        "MODEL.ROI_HEADS.NUM_CLASSES", NUM_CLASSES,
        # every class of every box passes the wrapped model's score threshold
        "MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.0,
        "MODEL.RPN.PRE_NMS_TOPK_TEST", 30,
        "MODEL.RPN.POST_NMS_TOPK_TEST", 10,
        # keeps the activations of the untrained network small, so that scores stay finite
        "MODEL.PIXEL_STD", [10000.0, 10000.0, 10000.0],
        "TEST.DETECTIONS_PER_IMAGE", MAX_DETECTIONS,
        "TEST.AUG.MIN_SIZES", (HEIGHT,),
        "TEST.AUG.MAX_SIZE", 200,
        "TEST.AUG.FLIP", True,
    ]  # fmt: skip
    cfg.merge_from_list(options + list(extra))
    return cfg


def make_model(cfg):
    torch.manual_seed(0)
    model = build_model(cfg)
    model.eval()
    return model


def make_image(seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (3, HEIGHT, WIDTH), generator=generator, dtype=torch.uint8)


def make_input(seed=0):
    return {"image": make_image(seed), "height": HEIGHT, "width": WIDTH}


def run(module, inputs):
    with torch.no_grad():
        return module(inputs)


def assert_same_instances(actual, expected, with_masks=True):
    assert len(actual) == len(expected)
    assert actual.image_size == expected.image_size
    assert torch.equal(actual.pred_classes, expected.pred_classes)
    assert torch.allclose(actual.scores, expected.scores, atol=1e-5)
    assert torch.allclose(actual.pred_boxes.tensor, expected.pred_boxes.tensor, atol=1e-3)
    if with_masks:
        assert actual.pred_masks.shape == expected.pred_masks.shape
        assert torch.equal(actual.pred_masks, expected.pred_masks)


@pytest.fixture(scope="module")
def cfg():
    return make_cfg()


@pytest.fixture(scope="module")
def model(cfg):
    return make_model(cfg)


def test_wrapper_is_a_module_under_both_import_paths(cfg, model):
    tta = GeneralizedRCNNWithTTA(cfg, model)
    assert isinstance(model, GeneralizedRCNN)
    assert isinstance(tta, torch.nn.Module)
    assert isinstance(tta, tta_module.GeneralizedRCNNWithTTA)
    assert isinstance(tta_module.GeneralizedRCNNWithTTA(cfg, model), GeneralizedRCNNWithTTA)


def test_output_format_with_masks(cfg, model):
    outputs = run(GeneralizedRCNNWithTTA(cfg, model), [make_input()])

    assert isinstance(outputs, list)
    assert len(outputs) == 1
    assert sorted(outputs[0]) == ["instances"]
    instances = outputs[0]["instances"]
    assert isinstance(instances, Instances)
    assert instances.image_size == (HEIGHT, WIDTH)
    assert sorted(instances.get_fields()) == ["pred_boxes", "pred_classes", "pred_masks", "scores"]

    count = len(instances)
    assert 1 <= count <= MAX_DETECTIONS
    assert isinstance(instances.pred_boxes, Boxes)
    boxes = instances.pred_boxes.tensor
    assert tuple(boxes.shape) == (count, 4)
    # boxes are given in the original image and lie inside it
    assert bool((boxes[:, 0] >= 0).all()) and bool((boxes[:, 1] >= 0).all())
    assert bool((boxes[:, 2] <= WIDTH).all()) and bool((boxes[:, 3] <= HEIGHT).all())
    assert bool((boxes[:, 2] > boxes[:, 0]).all()) and bool((boxes[:, 3] > boxes[:, 1]).all())
    scores = instances.scores
    assert tuple(scores.shape) == (count,)
    assert bool((scores > 0).all()) and bool((scores <= 1).all())
    assert scores.tolist() == sorted(scores.tolist(), reverse=True)
    classes = instances.pred_classes
    assert classes.dtype == torch.int64
    assert bool((classes >= 0).all()) and bool((classes < NUM_CLASSES).all())
    assert tuple(instances.pred_masks.shape) == (count, HEIGHT, WIDTH)
    assert instances.pred_masks.dtype == torch.bool


def test_single_unchanged_augmentation_reproduces_the_model(cfg, model):
    data = make_input()
    reference = run(model, [data])[0]["instances"]
    assert len(reference) >= 1

    mapper = DatasetMapperTTA([HEIGHT], 1000, False)
    result = run(GeneralizedRCNNWithTTA(cfg, model, mapper), [data])[0]["instances"]

    assert_same_instances(result, reference)


def test_default_mapper_is_built_from_cfg(cfg, model):
    data = make_input()
    default = run(GeneralizedRCNNWithTTA(cfg, model), [data])[0]["instances"]
    explicit = run(
        GeneralizedRCNNWithTTA(cfg, model, tta_mapper=DatasetMapperTTA(cfg)), [data]
    )[0]["instances"]
    assert len(default) >= 1
    assert_same_instances(default, explicit)


def test_custom_mapper_is_called_once_per_image_with_the_dataset_dict(cfg, model):
    seen = []
    inner = DatasetMapperTTA([HEIGHT], 1000, True)

    def mapper(dataset_dict):
        seen.append(
            (sorted(dataset_dict), tuple(dataset_dict["image"].shape), dataset_dict["image_id"])
        )
        return inner(dataset_dict)

    first = dict(make_input(1), image_id=11)
    second = dict(make_input(2), image_id=22)
    outputs = run(GeneralizedRCNNWithTTA(cfg, model, mapper), [first, second])

    assert seen == [
        (["height", "image", "image_id", "width"], (3, HEIGHT, WIDTH), 11),
        (["height", "image", "image_id", "width"], (3, HEIGHT, WIDTH), 22),
    ]
    assert len(outputs) == 2
    expected = run(GeneralizedRCNNWithTTA(cfg, model, inner), [first, second])
    for out, exp in zip(outputs, expected):
        assert len(out["instances"]) >= 1
        assert_same_instances(out["instances"], exp["instances"])


def test_batch_of_images_matches_images_one_by_one(cfg, model):
    tta = GeneralizedRCNNWithTTA(cfg, model)
    first, second = make_input(1), make_input(2)

    assert run(tta, []) == []
    together = run(tta, [first, second])
    assert len(together) == 2
    assert_same_instances(together[0]["instances"], run(tta, [first])[0]["instances"])
    assert_same_instances(together[1]["instances"], run(tta, [second])[0]["instances"])
    # the two random images do not give the same detections
    scores = [out["instances"].scores for out in together]
    assert scores[0].shape != scores[1].shape or not torch.equal(scores[0], scores[1])


def test_file_name_input_is_read_in_the_models_format(cfg, model, tmp_path):
    rgb = make_image(3).permute(1, 2, 0).numpy()
    path = str(tmp_path / "input.png")
    Image.fromarray(rgb).save(path)
    # cfg.INPUT.FORMAT is BGR
    bgr = torch.from_numpy(np.ascontiguousarray(rgb[:, :, ::-1].transpose(2, 0, 1)))
    tta = GeneralizedRCNNWithTTA(cfg, model)

    by_name = {"file_name": path}
    from_file = run(tta, [by_name])[0]["instances"]
    from_tensor = run(tta, [{"image": bgr, "height": HEIGHT, "width": WIDTH}])[0]["instances"]
    channels_swapped = run(
        tta, [{"image": bgr.flip(0), "height": HEIGHT, "width": WIDTH}]
    )[0]["instances"]

    assert by_name == {"file_name": path}  # the caller's dict is not changed
    assert from_file.image_size == (HEIGHT, WIDTH)
    assert len(from_file) >= 1
    assert_same_instances(from_file, from_tensor)
    assert tuple(from_file.pred_masks.shape) == (len(from_file), HEIGHT, WIDTH)
    assert len(channels_swapped) != len(from_file) or not torch.equal(
        channels_swapped.scores, from_file.scores
    )


def test_missing_file_is_an_error(cfg, model, tmp_path):
    tta = GeneralizedRCNNWithTTA(cfg, model)
    with pytest.raises(OSError):
        run(tta, [{"file_name": str(tmp_path / "missing.png")}])


def test_output_is_given_in_the_original_resolution(cfg, model):
    image = make_image()
    tta = GeneralizedRCNNWithTTA(cfg, model)
    same = run(tta, [{"image": image, "height": HEIGHT, "width": WIDTH}])[0]["instances"]
    doubled = run(tta, [{"image": image, "height": 2 * HEIGHT, "width": 2 * WIDTH}])[0][
        "instances"
    ]

    assert doubled.image_size == (2 * HEIGHT, 2 * WIDTH)
    assert len(doubled) == len(same) >= 1
    assert torch.equal(doubled.pred_classes, same.pred_classes)
    assert torch.allclose(doubled.scores, same.scores, atol=1e-5)
    assert torch.allclose(doubled.pred_boxes.tensor, 2 * same.pred_boxes.tensor, atol=1e-2)
    assert tuple(doubled.pred_masks.shape) == (len(doubled), 2 * HEIGHT, 2 * WIDTH)
    assert doubled.pred_masks.dtype == torch.bool


def test_detections_per_image_limits_the_merged_result(model):
    data = make_input()
    limits = {}
    for limit in (1, 2, MAX_DETECTIONS):
        cfg = make_cfg("TEST.DETECTIONS_PER_IMAGE", limit)
        limits[limit] = run(GeneralizedRCNNWithTTA(cfg, model), [data])[0]["instances"]

    assert len(limits[1]) == 1
    assert len(limits[2]) == 2
    assert 2 <= len(limits[MAX_DETECTIONS]) <= MAX_DETECTIONS
    # a smaller limit keeps the best scored detections of the larger one
    assert torch.allclose(limits[1].scores, limits[MAX_DETECTIONS].scores[:1], atol=1e-6)
    assert torch.allclose(limits[2].scores, limits[MAX_DETECTIONS].scores[:2], atol=1e-6)
    assert torch.allclose(
        limits[1].pred_boxes.tensor, limits[MAX_DETECTIONS].pred_boxes.tensor[:1], atol=1e-3
    )


def test_model_heads_work_again_after_tta_and_calls_repeat(cfg, model):
    data = make_input()
    before = run(model, [data])[0]["instances"]
    assert before.has("pred_masks")

    tta = GeneralizedRCNNWithTTA(cfg, model)
    first = run(tta, [data])[0]["instances"]
    after = run(model, [data])[0]["instances"]
    second = run(tta, [data])[0]["instances"]

    # the wrapped model still predicts masks after the wrapper has used it
    assert after.has("pred_masks")
    assert_same_instances(after, before)
    assert len(first) >= 1
    assert_same_instances(second, first)


def test_wrapper_keeps_its_own_copy_of_cfg(model):
    cfg = make_cfg()
    data = make_input()
    tta = GeneralizedRCNNWithTTA(cfg, model)
    before = run(tta, [data])[0]["instances"]

    cfg.merge_from_list(
        ["MODEL.MASK_ON", False, "TEST.DETECTIONS_PER_IMAGE", 1, "TEST.AUG.MIN_SIZES", (32,)]
    )
    after = run(tta, [data])[0]["instances"]

    assert after.has("pred_masks")
    assert len(before) >= 2
    assert_same_instances(after, before)


def test_without_mask_head_only_boxes_are_returned():
    cfg = make_cfg("MODEL.MASK_ON", False)
    model = make_model(cfg)
    data = make_input()

    instances = run(GeneralizedRCNNWithTTA(cfg, model), [data])[0]["instances"]
    assert sorted(instances.get_fields()) == ["pred_boxes", "pred_classes", "scores"]
    assert instances.image_size == (HEIGHT, WIDTH)
    assert 1 <= len(instances) <= MAX_DETECTIONS

    mapper = DatasetMapperTTA([HEIGHT], 1000, False)
    single = run(GeneralizedRCNNWithTTA(cfg, model, mapper), [data])[0]["instances"]
    reference = run(model, [data])[0]["instances"]
    assert len(reference) >= 1
    assert_same_instances(single, reference, with_masks=False)


def test_no_detection_gives_empty_instances(model):
    # no score is above 1, so the wrapped model detects nothing in any augmented image
    cfg = make_cfg("MODEL.ROI_HEADS.SCORE_THRESH_TEST", 1.0)
    silent_model = make_model(cfg)
    outputs = run(GeneralizedRCNNWithTTA(cfg, silent_model), [make_input()])

    instances = outputs[0]["instances"]
    assert len(instances) == 0
    assert instances.image_size == (HEIGHT, WIDTH)
    assert tuple(instances.pred_boxes.tensor.shape) == (0, 4)
    assert tuple(instances.scores.shape) == (0,)
    assert tuple(instances.pred_classes.shape) == (0,)
    assert tuple(instances.pred_masks.shape) == (0, HEIGHT, WIDTH)


def test_model_that_is_no_generalized_rcnn_is_rejected(cfg):
    with pytest.raises(AssertionError, match="TTA is only supported on GeneralizedRCNN"):
        GeneralizedRCNNWithTTA(cfg, torch.nn.Linear(2, 2))


def test_keypoint_cfg_is_rejected(model):
    cfg = make_cfg("MODEL.KEYPOINT_ON", True)
    with pytest.raises(AssertionError, match="TTA for keypoint is not supported yet"):
        GeneralizedRCNNWithTTA(cfg, model)


def test_precomputed_proposals_cfg_is_rejected(model):
    cfg = make_cfg("MODEL.LOAD_PROPOSALS", True)
    with pytest.raises(
        AssertionError, match="TTA for pre-computed proposals is not supported yet"
    ):
        GeneralizedRCNNWithTTA(cfg, model)
