"""PanopticDeepLab with the heads the project registers itself, on a tiny registered backbone.

With every parameter set to zero all predictions are exactly zero, which makes the losses and
the post-processed outputs computable by hand.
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
from detectron2.modeling import BACKBONE_REGISTRY, Backbone, build_model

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

DATASET_THING_1 = "nanolize_pdl_builtin_thing_is_1"
DATASET_THING_0 = "nanolize_pdl_builtin_thing_is_0"


@BACKBONE_REGISTRY.register()
class NanolizePdlTinyBackbone(Backbone):
    """Three feature maps at strides 4, 8 and 16."""

    def __init__(self, cfg, input_shape):
        super().__init__()
        self.res2 = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.res3 = nn.Conv2d(8, 8, kernel_size=2, stride=2)
        self.res5 = nn.Conv2d(8, 16, kernel_size=2, stride=2)

    @property
    def size_divisibility(self):
        return 16

    def forward(self, x):
        res2 = self.res2(x)
        res3 = self.res3(res2)
        return {"res2": res2, "res3": res3, "res5": self.res5(res3)}

    def output_shape(self):
        return {
            "res2": ShapeSpec(channels=8, stride=4),
            "res3": ShapeSpec(channels=8, stride=8),
            "res5": ShapeSpec(channels=16, stride=16),
        }


FEATURE_SHAPES = {
    "res2": ShapeSpec(channels=8, stride=4),
    "res3": ShapeSpec(channels=8, stride=8),
    "res5": ShapeSpec(channels=16, stride=16),
}


def make_cfg(dataset=DATASET_THING_1):
    MetadataCatalog.get(DATASET_THING_1).set(
        thing_dataset_id_to_contiguous_id={7: 1}, label_divisor=1000, ignore_label=255
    )
    MetadataCatalog.get(DATASET_THING_0).set(
        thing_dataset_id_to_contiguous_id={7: 0}, label_divisor=1000, ignore_label=255
    )
    cfg = get_cfg()
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.META_ARCHITECTURE = "PanopticDeepLab"
    cfg.MODEL.BACKBONE.NAME = "NanolizePdlTinyBackbone"
    cfg.MODEL.PIXEL_MEAN = [0.0, 0.0, 0.0]
    cfg.MODEL.PIXEL_STD = [1.0, 1.0, 1.0]
    cfg.INPUT.CROP.ENABLED = False
    cfg.DATASETS.TRAIN = (dataset,)

    head = cfg.MODEL.SEM_SEG_HEAD
    head.NAME = "PanopticDeepLabSemSegHead"
    head.IN_FEATURES = ["res2", "res3", "res5"]
    head.PROJECT_FEATURES = ["res2", "res3"]
    head.PROJECT_CHANNELS = [4, 8]
    head.ASPP_CHANNELS = 16
    head.ASPP_DILATIONS = [1, 2, 3]
    head.ASPP_DROPOUT = 0.1
    head.HEAD_CHANNELS = 16
    head.CONVS_DIM = 16
    head.COMMON_STRIDE = 4
    head.NUM_CLASSES = 3
    head.IGNORE_VALUE = 255
    head.LOSS_WEIGHT = 2.0
    head.LOSS_TYPE = "hard_pixel_mining"
    head.LOSS_TOP_K = 0.25
    head.NORM = "BN"
    head.USE_DEPTHWISE_SEPARABLE_CONV = False

    cfg.MODEL.INS_EMBED_HEAD = CfgNode()
    ins = cfg.MODEL.INS_EMBED_HEAD
    ins.NAME = "PanopticDeepLabInsEmbedHead"
    ins.IN_FEATURES = ["res2", "res3", "res5"]
    ins.PROJECT_FEATURES = ["res2", "res3"]
    ins.PROJECT_CHANNELS = [4, 8]
    ins.ASPP_CHANNELS = 16
    ins.ASPP_DILATIONS = [1, 2, 3]
    ins.ASPP_DROPOUT = 0.1
    ins.HEAD_CHANNELS = 8
    ins.CONVS_DIM = 16
    ins.COMMON_STRIDE = 4
    ins.NORM = "BN"
    ins.CENTER_LOSS_WEIGHT = 200.0
    ins.OFFSET_LOSS_WEIGHT = 0.01

    cfg.MODEL.PANOPTIC_DEEPLAB = CfgNode()
    pdl = cfg.MODEL.PANOPTIC_DEEPLAB
    pdl.STUFF_AREA = 2048
    pdl.CENTER_THRESHOLD = 0.1
    pdl.NMS_KERNEL = 7
    pdl.TOP_K_INSTANCE = 200
    pdl.PREDICT_INSTANCES = True
    pdl.USE_DEPTHWISE_SEPARABLE_CONV = False
    pdl.SIZE_DIVISIBILITY = -1
    pdl.BENCHMARK_NETWORK_SPEED = False
    return cfg


def zero_parameters(module):
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.zero_()


def features(batch=2, size=32):
    torch.manual_seed(0)
    return {
        "res2": torch.randn(batch, 8, size // 4, size // 4),
        "res3": torch.randn(batch, 8, size // 8, size // 8),
        "res5": torch.randn(batch, 16, size // 16, size // 16),
    }


def training_batch():
    """Two 16x16 images with constant targets, chosen so that the sums are easy."""
    first_sem_weights = torch.ones(16, 16)
    first_sem_weights[0, :8] = 3.0  # eight pixels of a small instance
    first_center_weights = torch.zeros(1, 16, 16)
    first_center_weights[:, :, :8] = 1.0
    first = {
        "image": torch.ones(3, 16, 16),
        "sem_seg": torch.ones(16, 16, dtype=torch.long),
        "sem_seg_weights": first_sem_weights,
        "center": torch.full((16, 16), 0.5),
        "center_weights": first_center_weights,
        "offset": torch.full((2, 16, 16), 2.0),
        "offset_weights": first_center_weights.clone(),
    }
    second = {
        "image": torch.ones(3, 16, 16),
        "sem_seg": torch.full((16, 16), 2, dtype=torch.long),
        "sem_seg_weights": torch.ones(16, 16),
        "center": torch.ones(16, 16),
        "center_weights": torch.ones(1, 16, 16),
        "offset": torch.full((2, 16, 16), -1.0),
        "offset_weights": torch.zeros(1, 16, 16),
    }
    return [first, second]


def test_default_head_name_is_registered_and_built():
    assert "PanopticDeepLabInsEmbedHead" in INS_EMBED_BRANCHES_REGISTRY
    head = build_ins_embed_branch(make_cfg(), FEATURE_SHAPES)
    assert isinstance(head, nn.Module)
    assert isinstance(head, INS_EMBED_BRANCHES_REGISTRY.get("PanopticDeepLabInsEmbedHead"))


def test_ins_embed_head_inference_gives_center_and_offset_maps_at_input_stride():
    torch.manual_seed(0)
    head = build_ins_embed_branch(make_cfg(), FEATURE_SHAPES)
    head.eval()
    with torch.no_grad():
        center, offset, center_losses, offset_losses = head(features(batch=2, size=32))

    assert center.shape == (2, 1, 32, 32)
    assert offset.shape == (2, 2, 32, 32)
    assert center_losses == {}
    assert offset_losses == {}
    assert torch.isfinite(center).all()
    assert torch.isfinite(offset).all()


def test_ins_embed_head_with_zero_parameters_predicts_zero():
    head = build_ins_embed_branch(make_cfg(), FEATURE_SHAPES)
    zero_parameters(head)
    head.eval()
    with torch.no_grad():
        center, offset, _, _ = head(features(batch=1, size=16))

    assert center.shape == (1, 1, 16, 16)
    assert offset.shape == (1, 2, 16, 16)
    assert center.abs().max().item() == 0.0
    assert offset.abs().max().item() == 0.0


def test_ins_embed_head_training_losses_are_weighted_means():
    head = build_ins_embed_branch(make_cfg(), FEATURE_SHAPES)
    zero_parameters(head)
    head.train()
    center_targets = torch.full((2, 1, 16, 16), 0.5)
    center_targets[1] = 1.0
    center_weights = torch.ones(2, 1, 16, 16)
    center_weights[0, :, :, 8:] = 0.0
    offset_targets = torch.full((2, 2, 16, 16), 2.0)
    offset_targets[1] = -1.0
    offset_weights = torch.zeros(2, 1, 16, 16)
    offset_weights[0, :, :, :8] = 1.0

    center, offset, center_losses, offset_losses = head(
        features(batch=2, size=16), center_targets, center_weights, offset_targets, offset_weights
    )

    assert center is None
    assert offset is None
    assert sorted(center_losses) == ["loss_center"]
    assert sorted(offset_losses) == ["loss_offset"]
    # predictions are zero: 200 * (128 * 0.5 ** 2 + 256 * 1.0 ** 2) / 384
    assert center_losses["loss_center"].item() == pytest.approx(150.0, rel=1e-5)
    # 0.01 * (2 channels * 128 pixels * |2.0|) / 128
    assert offset_losses["loss_offset"].item() == pytest.approx(0.04, rel=1e-5)


def test_ins_embed_head_losses_are_zero_when_all_weights_are_zero():
    torch.manual_seed(0)
    head = build_ins_embed_branch(make_cfg(), FEATURE_SHAPES)
    head.train()
    _, _, center_losses, offset_losses = head(
        features(batch=2, size=16),
        torch.ones(2, 1, 16, 16),
        torch.zeros(2, 1, 16, 16),
        torch.ones(2, 2, 16, 16),
        torch.zeros(2, 1, 16, 16),
    )

    assert center_losses["loss_center"].item() == 0.0
    assert offset_losses["loss_offset"].item() == 0.0
    assert center_losses["loss_center"].dim() == 0


def test_model_training_losses_with_zero_parameters():
    model = PanopticDeepLab(make_cfg())
    model.to("cpu")
    zero_parameters(model)
    model.train()
    losses = model(training_batch())

    assert sorted(losses) == ["loss_center", "loss_offset", "loss_sem_seg"]
    # Zero logits over three classes cost ln(3) a pixel. The hardest quarter of the 512 pixels
    # are the eight of weight 3 and 120 of weight 1; LOSS_WEIGHT doubles their mean.
    assert losses["loss_sem_seg"].item() == pytest.approx(
        2.0 * math.log(3.0) * (8 * 3 + 120) / 128, rel=1e-5
    )
    assert losses["loss_center"].item() == pytest.approx(150.0, rel=1e-5)
    assert losses["loss_offset"].item() == pytest.approx(0.04, rel=1e-5)
    for value in losses.values():
        assert value.dim() == 0


def test_model_training_ignores_pixels_with_the_ignore_value():
    cfg = make_cfg()
    cfg.MODEL.SEM_SEG_HEAD.LOSS_TOP_K = 1.0
    cfg.MODEL.SEM_SEG_HEAD.LOSS_WEIGHT = 1.0
    model = PanopticDeepLab(cfg)
    zero_parameters(model)
    model.train()
    batch = training_batch()
    batch[1]["sem_seg"] = torch.full((16, 16), 255, dtype=torch.long)
    for item in batch:
        del item["sem_seg_weights"]
    losses = model(batch)

    # the ignored half of the pixels costs nothing, and the mean runs over all 512
    assert losses["loss_sem_seg"].item() == pytest.approx(math.log(3.0) / 2, rel=1e-5)


def test_model_training_losses_backpropagate():
    torch.manual_seed(0)
    model = PanopticDeepLab(make_cfg())
    model.train()
    losses = model(training_batch())
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(gradients) > 0
    assert any(g.abs().sum().item() > 0 for g in gradients)


def test_model_inference_with_zero_parameters_is_one_stuff_segment():
    cfg = make_cfg()
    cfg.MODEL.PANOPTIC_DEEPLAB.STUFF_AREA = 1024
    model = PanopticDeepLab(cfg)
    zero_parameters(model)
    model.eval()
    with torch.no_grad():
        results = model([{"image": torch.ones(3, 32, 32), "height": 32, "width": 32}])

    assert len(results) == 1
    assert sorted(results[0]) == ["panoptic_seg", "sem_seg"]
    sem_seg = results[0]["sem_seg"]
    assert sem_seg.shape == (3, 32, 32)
    assert sem_seg.abs().max().item() == 0.0
    panoptic, segments_info = results[0]["panoptic_seg"]
    assert segments_info is None
    assert panoptic.shape == (32, 32)
    # class 0 wins the tie, is stuff, and its 1024 pixels reach STUFF_AREA
    assert panoptic.unique().tolist() == [0]


def test_model_inference_voids_stuff_below_the_area_limit():
    cfg = make_cfg()
    cfg.MODEL.PANOPTIC_DEEPLAB.STUFF_AREA = 1025
    model = PanopticDeepLab(cfg)
    zero_parameters(model)
    model.eval()
    with torch.no_grad():
        results = model([{"image": torch.ones(3, 32, 32), "height": 32, "width": 32}])

    assert results[0]["panoptic_seg"][0].unique().tolist() == [-1]
    assert "instances" not in results[0]


def test_model_inference_voids_thing_pixels_without_a_center():
    cfg = make_cfg(DATASET_THING_0)
    cfg.MODEL.PANOPTIC_DEEPLAB.STUFF_AREA = 1
    model = PanopticDeepLab(cfg)
    zero_parameters(model)
    model.eval()
    with torch.no_grad():
        results = model([{"image": torch.ones(3, 32, 32), "height": 32, "width": 32}])

    # class 0 is a thing class here and no center is predicted
    assert results[0]["panoptic_seg"][0].unique().tolist() == [-1]
    assert "instances" not in results[0]


def test_model_inference_pads_to_backbone_divisibility_and_resizes_output():
    torch.manual_seed(0)
    model = build_model(make_cfg())
    assert isinstance(model, PanopticDeepLab)
    model.eval()
    inputs = [
        {"image": torch.rand(3, 20, 40), "height": 40, "width": 80},
        {"image": torch.rand(3, 32, 24), "height": 32, "width": 24},
    ]
    with torch.no_grad():
        results = model(inputs)

    assert len(results) == 2
    assert results[0]["sem_seg"].shape == (3, 40, 80)
    assert results[1]["sem_seg"].shape == (3, 32, 24)
    for result in results:
        panoptic = result["panoptic_seg"][0]
        assert panoptic.shape == result["sem_seg"].shape[1:]
        assert not panoptic.dtype.is_floating_point
        assert torch.isfinite(result["sem_seg"]).all()
        # stuff is 0 or 2000, things 1000 + instance id, void -1
        for label in panoptic.unique().tolist():
            assert label == -1 or label // 1000 in (0, 1, 2)
            if label >= 0 and label // 1000 != 1:
                assert label % 1000 == 0
        if "instances" in result:
            assert result["instances"].image_size == tuple(panoptic.shape)
            assert set(result["instances"].pred_classes.tolist()) == {1}


def test_unexpected_semantic_loss_type_is_refused():
    cfg = make_cfg()
    cfg.MODEL.SEM_SEG_HEAD.LOSS_TYPE = "nanolize_bogus"
    with pytest.raises(ValueError, match="Unexpected loss type: nanolize_bogus"):
        PanopticDeepLab(cfg)


def test_depthwise_separable_settings_must_agree_and_build_when_they_do():
    cfg = make_cfg()
    cfg.MODEL.SEM_SEG_HEAD.USE_DEPTHWISE_SEPARABLE_CONV = True
    with pytest.raises(AssertionError):
        PanopticDeepLab(cfg)

    cfg.MODEL.PANOPTIC_DEEPLAB.USE_DEPTHWISE_SEPARABLE_CONV = True
    model = PanopticDeepLab(cfg)
    zero_parameters(model)
    model.eval()
    with torch.no_grad():
        results = model([{"image": torch.ones(3, 32, 32), "height": 32, "width": 32}])
    assert results[0]["sem_seg"].shape == (3, 32, 32)
    assert results[0]["sem_seg"].abs().max().item() == 0.0


def test_device_follows_the_model():
    model = PanopticDeepLab(make_cfg())
    model.to("cpu")
    assert model.device == torch.device("cpu")
    assert isinstance(model.device, torch.device)
