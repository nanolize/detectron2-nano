"""PanopticDeepLab.forward with user-registered backbone and heads.

The backbone, the semantic head and the instance embedding head are looked up by name in the
public registries, so the tests register tiny ones of their own that return chosen predictions
and record what the meta architecture hands them.
"""

import math
import os
import sys

import pytest
import torch
from torch import nn

from detectron2.config import CfgNode, get_cfg
from detectron2.data import MetadataCatalog
from detectron2.layers import ShapeSpec
from detectron2.modeling import BACKBONE_REGISTRY, SEM_SEG_HEADS_REGISTRY, Backbone, build_model
from detectron2.structures import Instances

try:
    import panoptic_deeplab  # noqa: F401
except ImportError:
    sys.path.insert(
        0,
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            os.pardir,
            os.pardir,
            os.pardir,
            "projects",
            "Panoptic-DeepLab",
        ),
    )

from panoptic_deeplab.panoptic_seg import (  # noqa: E402
    INS_EMBED_BRANCHES_REGISTRY,
    PanopticDeepLab,
    build_ins_embed_branch,
)

DATASET = "nanolize_pdl_plugin_dataset"
# What the registered heads return and what they were called with.
STATE = {}


@BACKBONE_REGISTRY.register()
class NanolizePdlPluginBackbone(Backbone):
    """Hands the normalized, padded batch through unchanged."""

    def __init__(self, cfg, input_shape):
        super().__init__()

    def forward(self, x):
        return {"full": x}

    def output_shape(self):
        return {"full": ShapeSpec(channels=3, stride=1)}


@SEM_SEG_HEADS_REGISTRY.register()
class NanolizePdlPluginSemSegHead(nn.Module):
    def __init__(self, cfg, input_shape):
        super().__init__()
        self.ignore_value = cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE
        STATE["sem_input_shape"] = input_shape

    def forward(self, features, targets=None, weights=None):
        STATE["sem_call"] = (features, targets, weights)
        if self.training:
            return None, {"loss_sem_seg": torch.tensor(1.5)}
        return STATE["sem_seg"], {}


@INS_EMBED_BRANCHES_REGISTRY.register()
class NanolizePdlPluginInsEmbedHead(nn.Module):
    def __init__(self, cfg, input_shape):
        super().__init__()
        STATE["ins_input_shape"] = input_shape

    def forward(
        self,
        features,
        center_targets=None,
        center_weights=None,
        offset_targets=None,
        offset_weights=None,
    ):
        STATE["ins_call"] = (features, center_targets, center_weights, offset_targets, offset_weights)
        if self.training:
            return None, None, {"loss_center": torch.tensor(2.5)}, {"loss_offset": torch.tensor(3.5)}
        return STATE["center"], STATE["offset"], {}, {}


def make_cfg(**panoptic_options):
    MetadataCatalog.get(DATASET).set(
        thing_dataset_id_to_contiguous_id={11: 1}, label_divisor=1000, ignore_label=255
    )
    cfg = get_cfg()
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.META_ARCHITECTURE = "PanopticDeepLab"
    cfg.MODEL.BACKBONE.NAME = "NanolizePdlPluginBackbone"
    cfg.MODEL.SEM_SEG_HEAD.NAME = "NanolizePdlPluginSemSegHead"
    cfg.MODEL.SEM_SEG_HEAD.USE_DEPTHWISE_SEPARABLE_CONV = False
    cfg.MODEL.INS_EMBED_HEAD = CfgNode()
    cfg.MODEL.INS_EMBED_HEAD.NAME = "NanolizePdlPluginInsEmbedHead"
    cfg.MODEL.PANOPTIC_DEEPLAB = CfgNode()
    cfg.MODEL.PANOPTIC_DEEPLAB.STUFF_AREA = 4
    cfg.MODEL.PANOPTIC_DEEPLAB.CENTER_THRESHOLD = 0.1
    cfg.MODEL.PANOPTIC_DEEPLAB.NMS_KERNEL = 3
    cfg.MODEL.PANOPTIC_DEEPLAB.TOP_K_INSTANCE = 10
    cfg.MODEL.PANOPTIC_DEEPLAB.PREDICT_INSTANCES = True
    cfg.MODEL.PANOPTIC_DEEPLAB.USE_DEPTHWISE_SEPARABLE_CONV = False
    cfg.MODEL.PANOPTIC_DEEPLAB.SIZE_DIVISIBILITY = -1
    cfg.MODEL.PANOPTIC_DEEPLAB.BENCHMARK_NETWORK_SPEED = False
    cfg.MODEL.PIXEL_MEAN = [10.0, 20.0, 30.0]
    cfg.MODEL.PIXEL_STD = [2.0, 4.0, 5.0]
    cfg.DATASETS.TRAIN = (DATASET,)
    for key, value in panoptic_options.items():
        cfg.MODEL.PANOPTIC_DEEPLAB[key] = value
    return cfg


def make_model(training=False, **panoptic_options):
    STATE.clear()
    model = PanopticDeepLab(make_cfg(**panoptic_options))
    model.to("cpu")
    model.train(training)
    return model


# An 8x8 scene: class 1 is the only thing class, classes 0 and 2 are stuff.
#   two thing blobs (rows 1-3 x cols 0-2 and rows 4-6 x cols 5-7), three pixels of class 2
#   in the top right corner, class 0 elsewhere.
def scene_classes():
    classes = torch.zeros(8, 8, dtype=torch.long)
    classes[1:4, 0:3] = 1
    classes[4:7, 5:8] = 1
    classes[0, 5:8] = 2
    return classes


def scene_predictions(peaks=((2, 1, 0.9), (5, 6, 0.8))):
    classes = scene_classes()
    logits = torch.zeros(3, 8, 8)
    logits.scatter_(0, classes.unsqueeze(0), 10.0)
    center = torch.zeros(1, 8, 8)
    for y, x, value in peaks:
        center[0, y, x] = value
    # Every pixel of the left half points at (2, 1), every pixel of the right half at (5, 6).
    ys, xs = torch.meshgrid(torch.arange(8.0), torch.arange(8.0), indexing="ij")
    offset = torch.zeros(2, 8, 8)
    offset[0, :, :4] = 2 - ys[:, :4]
    offset[1, :, :4] = 1 - xs[:, :4]
    offset[0, :, 4:] = 5 - ys[:, 4:]
    offset[1, :, 4:] = 6 - xs[:, 4:]
    return logits, center, offset


def run_scene(model, peaks=((2, 1, 0.9), (5, 6, 0.8)), height=8, width=8):
    logits, center, offset = scene_predictions(peaks)
    STATE["sem_seg"] = logits.unsqueeze(0)
    STATE["center"] = center.unsqueeze(0)
    STATE["offset"] = offset.unsqueeze(0)
    inputs = [{"image": torch.zeros(3, 8, 8), "height": height, "width": width}]
    with torch.no_grad():
        return model(inputs)


def expected_panoptic(first=1001, second=1002):
    expected = torch.zeros(8, 8, dtype=torch.long)
    expected[1:4, 0:3] = first
    expected[4:7, 5:8] = second
    expected[0, 5:8] = -1  # three pixels of stuff are fewer than STUFF_AREA = 4
    return expected


THING_PROBABILITY = math.exp(10.0) / (math.exp(10.0) + 2.0)


def test_inference_merges_semantic_and_instance_predictions():
    model = make_model()
    results = run_scene(model)

    assert isinstance(results, list)
    assert len(results) == 1
    result = results[0]
    assert sorted(result) == ["instances", "panoptic_seg", "sem_seg"]

    logits = scene_predictions()[0]
    assert result["sem_seg"].shape == (3, 8, 8)
    assert torch.allclose(result["sem_seg"], logits, atol=1e-5)

    panoptic, segments_info = result["panoptic_seg"]
    assert segments_info is None
    assert panoptic.shape == (8, 8)
    assert not panoptic.dtype.is_floating_point
    assert panoptic.tolist() == expected_panoptic().tolist()


def test_inference_instances_have_class_mask_box_and_score():
    model = make_model()
    instances = run_scene(model)[0]["instances"]

    assert isinstance(instances, Instances)
    assert len(instances) == 2
    assert instances.image_size == (8, 8)
    assert instances.pred_classes.tolist() == [1, 1]

    masks = instances.pred_masks
    assert masks.shape == (2, 8, 8)
    assert masks.dtype == torch.bool
    assert masks[0].tolist() == (expected_panoptic() == 1001).tolist()
    assert masks[1].tolist() == (expected_panoptic() == 1002).tolist()

    assert instances.pred_boxes.tensor.tolist() == [[0.0, 1.0, 3.0, 4.0], [5.0, 4.0, 8.0, 7.0]]

    # mean semantic probability of the class inside the mask times the center score there
    assert instances.scores.shape == (2,)
    assert instances.scores.tolist() == pytest.approx(
        [THING_PROBABILITY * 0.9, THING_PROBABILITY * 0.8], rel=1e-5
    )


def test_inference_resizes_to_requested_height_and_width():
    model = make_model()
    result = run_scene(model, height=16, width=16)[0]

    assert result["sem_seg"].shape == (3, 16, 16)
    panoptic = result["panoptic_seg"][0]
    assert panoptic.shape == (16, 16)
    assert not panoptic.dtype.is_floating_point
    # the logits are enlarged bilinearly: the class of a pixel well inside a region is kept
    classes = result["sem_seg"].argmax(dim=0)
    assert classes[3:7, 1:5].unique().tolist() == [1]
    assert classes[9:13, 11:15].unique().tolist() == [1]
    assert classes[14:, :8].unique().tolist() == [0]
    assert panoptic[14:, :8].unique().tolist() == [0]
    instances = result["instances"]
    assert instances.image_size == (16, 16)
    assert instances.pred_masks.shape[1:] == (16, 16)
    assert set(instances.pred_classes.tolist()) == {1}


def test_predict_instances_false_leaves_instances_out():
    model = make_model(PREDICT_INSTANCES=False)
    result = run_scene(model)[0]

    assert sorted(result) == ["panoptic_seg", "sem_seg"]
    assert result["panoptic_seg"][0].tolist() == expected_panoptic().tolist()


def test_no_center_above_threshold_gives_void_things_and_no_instances():
    model = make_model()
    # 0.05 is below CENTER_THRESHOLD = 0.1
    result = run_scene(model, peaks=((2, 1, 0.05), (5, 6, 0.05)))[0]

    assert sorted(result) == ["panoptic_seg", "sem_seg"]
    assert result["panoptic_seg"][0].tolist() == expected_panoptic(first=-1, second=-1).tolist()


def test_center_threshold_from_config_decides_which_centers_count():
    peaks = ((2, 1, 0.9), (5, 6, 0.3))
    low = run_scene(make_model(CENTER_THRESHOLD=0.2), peaks=peaks)[0]
    high = run_scene(make_model(CENTER_THRESHOLD=0.5), peaks=peaks)[0]

    assert low["panoptic_seg"][0].tolist() == expected_panoptic().tolist()
    assert len(low["instances"]) == 2
    # with one center left every thing pixel is grouped to it
    assert high["panoptic_seg"][0].tolist() == expected_panoptic(first=1001, second=1001).tolist()
    assert len(high["instances"]) == 1
    assert high["instances"].pred_boxes.tensor.tolist() == [[0.0, 1.0, 8.0, 7.0]]


def test_nms_kernel_from_config_suppresses_neighbouring_centers():
    # a weaker peak two pixels to the right of the first one
    peaks = ((2, 1, 0.9), (2, 3, 0.7))
    small = run_scene(make_model(NMS_KERNEL=3), peaks=peaks)[0]
    large = run_scene(make_model(NMS_KERNEL=7), peaks=peaks)[0]

    # kernel 3: both peaks are local maxima, in row-major order (2, 1) then (2, 3)
    assert len(small["instances"]) == 2
    # kernel 7: (2, 3) lies in the window of the stronger peak and is dropped
    assert len(large["instances"]) == 1
    assert large["panoptic_seg"][0].tolist() == expected_panoptic(first=1001, second=1001).tolist()


def test_stuff_area_from_config_keeps_or_voids_small_stuff():
    kept = run_scene(make_model(STUFF_AREA=3))[0]["panoptic_seg"][0]
    voided = run_scene(make_model(STUFF_AREA=4))[0]["panoptic_seg"][0]

    assert kept[0, 5:8].tolist() == [2000, 2000, 2000]
    assert voided[0, 5:8].tolist() == [-1, -1, -1]
    # class 0 covers 43 pixels
    assert run_scene(make_model(STUFF_AREA=43))[0]["panoptic_seg"][0][7, 0].item() == 0
    assert run_scene(make_model(STUFF_AREA=44))[0]["panoptic_seg"][0][7, 0].item() == -1


def test_benchmark_network_speed_returns_empty_list():
    model = make_model(BENCHMARK_NETWORK_SPEED=True)
    assert run_scene(model) == []
    assert "sem_call" in STATE and "ins_call" in STATE


def test_images_are_normalized_before_the_backbone():
    model = make_model()
    logits, center, offset = scene_predictions()
    STATE.update(sem_seg=logits[None], center=center[None], offset=offset[None])
    image = torch.empty(3, 8, 8)
    image[0] = 14.0
    image[1] = 12.0
    image[2] = 40.0
    with torch.no_grad():
        model([{"image": image, "height": 8, "width": 8}])

    features = STATE["sem_call"][0]
    assert sorted(features) == ["full"]
    seen = features["full"]
    assert seen.shape == (1, 3, 8, 8)
    assert seen[0, :, 0, 0].tolist() == pytest.approx([2.0, -2.0, 2.0])
    assert torch.allclose(seen[0, 0], torch.full((8, 8), 2.0))
    assert torch.allclose(STATE["ins_call"][0]["full"], seen)
    # without ground truth the heads get no targets
    assert STATE["sem_call"][1] is None
    assert STATE["sem_call"][2] is None
    assert STATE["ins_call"][1:] == (None, None, None, None)


def test_size_divisibility_pads_images_and_batches_two_sizes():
    model = make_model(SIZE_DIVISIBILITY=8)
    logits, center, offset = scene_predictions()
    padded = (2, 3, 8, 16)
    STATE["sem_seg"] = torch.zeros(2, 3, 8, 16)
    STATE["sem_seg"][:, 0] = 5.0
    STATE["center"] = torch.zeros(2, 1, 8, 16)
    STATE["offset"] = torch.zeros(2, 2, 8, 16)
    inputs = [
        {"image": torch.full((3, 6, 10), 30.0), "height": 6, "width": 10},
        {"image": torch.full((3, 8, 4), 30.0), "height": 8, "width": 4},
    ]
    with torch.no_grad():
        results = model(inputs)

    seen = STATE["sem_call"][0]["full"]
    assert seen.shape == padded
    # (30 - 10) / 2 inside the image, zero in the padding
    assert seen[0, 0, :6, :10].unique().tolist() == [10.0]
    assert seen[0, 0, 6:, :].unique().tolist() == [0.0]
    assert seen[0, 0, :, 10:].unique().tolist() == [0.0]
    assert seen[1, 0, :, :4].unique().tolist() == [10.0]
    assert seen[1, 0, :, 4:].unique().tolist() == [0.0]

    assert len(results) == 2
    assert results[0]["sem_seg"].shape == (3, 6, 10)
    assert results[1]["sem_seg"].shape == (3, 8, 4)
    assert results[0]["panoptic_seg"][0].shape == (6, 10)
    assert results[1]["panoptic_seg"][0].shape == (8, 4)
    # class 0 everywhere, a stuff class with enough area
    assert results[0]["panoptic_seg"][0].unique().tolist() == [0]
    assert results[1]["panoptic_seg"][0].unique().tolist() == [0]
    assert "instances" not in results[0]


def test_training_returns_the_losses_of_both_heads():
    model = make_model(training=True)
    inputs = [
        {
            "image": torch.zeros(3, 4, 6),
            "sem_seg": torch.ones(4, 6, dtype=torch.long),
            "sem_seg_weights": torch.full((4, 6), 3.0),
            "center": torch.full((4, 6), 0.5),
            "center_weights": torch.ones(1, 4, 6),
            "offset": torch.full((2, 4, 6), 2.0),
            "offset_weights": torch.ones(1, 4, 6),
        },
        {
            "image": torch.zeros(3, 2, 8),
            "sem_seg": torch.full((2, 8), 2, dtype=torch.long),
            "sem_seg_weights": torch.full((2, 8), 1.0),
            "center": torch.full((2, 8), 0.25),
            "center_weights": torch.ones(1, 2, 8),
            "offset": torch.full((2, 2, 8), -1.0),
            "offset_weights": torch.ones(1, 2, 8),
        },
    ]
    losses = model(inputs)

    assert sorted(losses) == ["loss_center", "loss_offset", "loss_sem_seg"]
    assert losses["loss_sem_seg"].item() == 1.5
    assert losses["loss_center"].item() == 2.5
    assert losses["loss_offset"].item() == 3.5

    features, targets, weights = STATE["sem_call"]
    assert features["full"].shape == (2, 3, 4, 8)
    # semantic targets are padded with the head's ignore value, weights with zero
    assert targets.shape == (2, 4, 8)
    assert targets[0, :, :6].unique().tolist() == [1]
    assert targets[0, :, 6:].unique().tolist() == [255]
    assert targets[1, :2].unique().tolist() == [2]
    assert targets[1, 2:].unique().tolist() == [255]
    assert weights.shape == (2, 4, 8)
    assert weights[0, :, :6].unique().tolist() == [3.0]
    assert weights[0, :, 6:].unique().tolist() == [0.0]
    assert weights[1, :2].unique().tolist() == [1.0]
    assert weights[1, 2:].unique().tolist() == [0.0]

    center_targets, center_weights, offset_targets, offset_weights = STATE["ins_call"][1:]
    assert center_targets.shape == (2, 1, 4, 8)
    assert center_targets[0, 0, :, :6].unique().tolist() == [0.5]
    assert center_targets[0, 0, :, 6:].unique().tolist() == [0.0]
    assert center_targets[1, 0, :2].unique().tolist() == [0.25]
    assert center_weights.shape == (2, 1, 4, 8)
    assert center_weights[0, 0, :, :6].unique().tolist() == [1.0]
    assert center_weights[1, 0, 2:].unique().tolist() == [0.0]
    assert offset_targets.shape == (2, 2, 4, 8)
    assert offset_targets[0, :, :, :6].unique().tolist() == [2.0]
    assert offset_targets[1, :, :2].unique().tolist() == [-1.0]
    assert offset_targets[1, :, 2:].unique().tolist() == [0.0]
    assert offset_weights.shape == (2, 1, 4, 8)
    assert offset_weights[1, 0, :2].unique().tolist() == [1.0]
    assert offset_weights[1, 0, 2:].unique().tolist() == [0.0]


def test_training_without_semantic_weights_or_instance_targets():
    model = make_model(training=True)
    losses = model([{"image": torch.zeros(3, 4, 4), "sem_seg": torch.ones(4, 4, dtype=torch.long)}])

    assert sorted(losses) == ["loss_center", "loss_offset", "loss_sem_seg"]
    assert STATE["sem_call"][1].tolist() == [[[1] * 4] * 4]
    assert STATE["sem_call"][2] is None
    assert STATE["ins_call"][1:] == (None, None, None, None)


def test_train_then_eval_switches_between_losses_and_predictions():
    model = make_model(training=True)
    losses = model([{"image": torch.zeros(3, 8, 8)}])
    assert sorted(losses) == ["loss_center", "loss_offset", "loss_sem_seg"]

    model.eval()
    results = run_scene(model)
    assert results[0]["panoptic_seg"][0].tolist() == expected_panoptic().tolist()

    model.train()
    assert sorted(model([{"image": torch.zeros(3, 8, 8)}])) == [
        "loss_center",
        "loss_offset",
        "loss_sem_seg",
    ]


def test_heads_are_built_from_the_backbone_output_shape():
    make_model()
    assert sorted(STATE["sem_input_shape"]) == ["full"]
    assert STATE["sem_input_shape"]["full"].channels == 3
    assert STATE["sem_input_shape"]["full"].stride == 1
    assert sorted(STATE["ins_input_shape"]) == ["full"]
    assert STATE["ins_input_shape"]["full"].stride == 1


def test_build_ins_embed_branch_instantiates_the_registered_name():
    cfg = make_cfg()
    STATE.clear()
    shape = {"p": ShapeSpec(channels=7, stride=2)}
    head = build_ins_embed_branch(cfg, shape)

    assert isinstance(head, NanolizePdlPluginInsEmbedHead)
    assert STATE["ins_input_shape"] == shape
    assert "NanolizePdlPluginInsEmbedHead" in INS_EMBED_BRANCHES_REGISTRY
    assert INS_EMBED_BRANCHES_REGISTRY.get("NanolizePdlPluginInsEmbedHead") == (
        NanolizePdlPluginInsEmbedHead
    )


def test_build_ins_embed_branch_rejects_an_unregistered_name():
    cfg = make_cfg()
    cfg.MODEL.INS_EMBED_HEAD.NAME = "NanolizePdlNoSuchHead"
    with pytest.raises(KeyError):
        build_ins_embed_branch(cfg, {"p": ShapeSpec(channels=7, stride=2)})
    with pytest.raises(KeyError):
        PanopticDeepLab(cfg)


def test_mismatched_depthwise_separable_settings_are_refused():
    cfg = make_cfg(USE_DEPTHWISE_SEPARABLE_CONV=True)
    with pytest.raises(AssertionError):
        PanopticDeepLab(cfg)


def test_registered_as_meta_architecture_and_device_is_cpu():
    model = build_model(make_cfg())
    assert isinstance(model, PanopticDeepLab)
    assert isinstance(model, nn.Module)
    model.to("cpu")
    assert model.device == torch.device("cpu")
