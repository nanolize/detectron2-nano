# Copyright (c) Facebook, Inc. and its affiliates.
import math
import pytest
import torch
from torch.nn import functional as F

import detectron2.modeling as modeling
import detectron2.modeling.meta_arch as meta_arch
from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling.meta_arch.semantic_seg import (
    SEM_SEG_HEADS_REGISTRY,
    SemSegFPNHead,
    build_sem_seg_head,
)


def fill_constant(module, value):
    with torch.no_grad():
        for param in module.parameters():
            param.fill_(value)


def fill_linspace(module):
    # every parameter gets values that depend on its own shape only
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(torch.linspace(-1.0, 1.0, param.numel()).reshape(param.shape))


def shapes_of(module):
    return {name: tuple(value.shape) for name, value in module.state_dict().items()}


def single_level_head(**kwargs):
    options = {"num_classes": 2, "conv_dims": 3, "common_stride": 4}
    options.update(kwargs)
    return SemSegFPNHead({"p2": ShapeSpec(channels=2, stride=4)}, **options)


def test_empty_input_shape_is_rejected():
    with pytest.raises(ValueError) as info:
        SemSegFPNHead({}, num_classes=3, conv_dims=4, common_stride=4)
    assert str(info.value) == "SemSegFPNHead(input_shape=) cannot be empty!"


def test_single_level_parameters():
    head = single_level_head()
    assert isinstance(head, torch.nn.Module)
    assert shapes_of(head) == {
        "p2.0.weight": (3, 2, 3, 3),
        "p2.0.bias": (3,),
        "predictor.weight": (2, 3, 1, 1),
        "predictor.bias": (2,),
    }


def test_multi_level_parameters_follow_the_strides():
    # a level at the common stride has one conv, and each doubling of the stride adds one more
    head = SemSegFPNHead(
        {
            "p4": ShapeSpec(channels=5, stride=16),
            "p2": ShapeSpec(channels=2, stride=4),
            "p3": ShapeSpec(channels=6, stride=8),
        },
        num_classes=3,
        conv_dims=4,
        common_stride=4,
    )
    assert shapes_of(head) == {
        "p2.0.weight": (4, 2, 3, 3),
        "p2.0.bias": (4,),
        "p3.0.weight": (4, 6, 3, 3),
        "p3.0.bias": (4,),
        "p4.0.weight": (4, 5, 3, 3),
        "p4.0.bias": (4,),
        "p4.2.weight": (4, 4, 3, 3),
        "p4.2.bias": (4,),
        "predictor.weight": (3, 4, 1, 1),
        "predictor.bias": (3,),
    }


def test_group_norm_replaces_the_conv_bias():
    head = single_level_head(conv_dims=32, norm="GN")
    assert shapes_of(head) == {
        "p2.0.weight": (32, 2, 3, 3),
        "p2.0.norm.weight": (32,),
        "p2.0.norm.bias": (32,),
        "predictor.weight": (2, 32, 1, 1),
        "predictor.bias": (2,),
    }


def test_layers_single_level_values():
    head = single_level_head()
    fill_constant(head, 0.5)
    features = {"p2": torch.ones(1, 2, 3, 3)}
    with torch.no_grad():
        out = head.layers(features)
    assert out.shape == (1, 2, 3, 3)
    # 3x3 conv with zero padding over ones: 2 channels * taps * 0.5 + 0.5, then relu,
    # then the 1x1 predictor: 3 channels * 0.5 * value + 0.5
    conv = torch.tensor([[4.5, 6.5, 4.5], [6.5, 9.5, 6.5], [4.5, 6.5, 4.5]])
    expected = (1.5 * conv + 0.5).expand(1, 2, 3, 3)
    assert torch.allclose(out, expected, atol=1e-5)


def test_layers_applies_relu_before_the_predictor():
    head = single_level_head()
    fill_constant(head, 0.5)
    with torch.no_grad():
        out = head.layers({"p2": -torch.ones(1, 2, 3, 3)})
    # every conv response is negative (at most -4 + 0.5), relu makes it 0, the bias remains
    assert torch.allclose(out, torch.full((1, 2, 3, 3), 0.5), atol=1e-6)


def test_layers_sums_levels_at_the_common_stride():
    head = SemSegFPNHead(
        {
            "p2": ShapeSpec(channels=1, stride=4),
            "p3": ShapeSpec(channels=1, stride=8),
            "p4": ShapeSpec(channels=1, stride=16),
        },
        num_classes=2,
        conv_dims=1,
        common_stride=4,
    )
    with torch.no_grad():
        for name, param in head.named_parameters():
            if name.endswith("bias"):
                param.fill_(0.0)
            elif name.startswith("predictor"):
                param.copy_(torch.tensor([1.0, -2.0]).reshape(2, 1, 1, 1))
            else:
                # a 3x3 kernel that copies its input
                param.fill_(0.0)
                param[0, 0, 1, 1] = 1.0
    features = {
        "p2": torch.full((1, 1, 4, 4), 1.0),
        "p3": torch.full((1, 1, 2, 2), 10.0),
        "p4": torch.full((1, 1, 1, 1), 100.0),
    }
    with torch.no_grad():
        out = head.layers(features)
    assert out.shape == (1, 2, 4, 4)
    assert torch.allclose(out[0, 0], torch.full((4, 4), 111.0), atol=1e-4)
    assert torch.allclose(out[0, 1], torch.full((4, 4), -222.0), atol=1e-4)
    # only the levels of the head are read: an extra feature changes nothing
    features["p6"] = torch.full((1, 1, 7, 7), 5.0)
    with torch.no_grad():
        again = head.layers(features)
    assert torch.equal(again, out)


def test_layers_bilinear_upsampling_of_a_coarse_level():
    head = SemSegFPNHead(
        {"p2": ShapeSpec(channels=1, stride=4), "p3": ShapeSpec(channels=1, stride=8)},
        num_classes=1,
        conv_dims=1,
        common_stride=4,
    )
    with torch.no_grad():
        for name, param in head.named_parameters():
            param.fill_(0.0)
            if name.endswith("weight") and param.shape[-1] == 3:
                param[0, 0, 1, 1] = 1.0
            elif name.endswith("weight"):
                param.fill_(1.0)
    features = {
        "p2": torch.zeros(1, 1, 2, 4),
        "p3": torch.tensor([[[[0.0, 4.0]]]]),
    }
    with torch.no_grad():
        out = head.layers(features)
    # bilinear x2 without aligned corners of the row [0, 4]
    expected = torch.tensor([[0.0, 1.0, 3.0, 4.0], [0.0, 1.0, 3.0, 4.0]])
    assert out.shape == (1, 1, 2, 4)
    assert torch.allclose(out[0, 0], expected, atol=1e-5)


def test_layers_pinned_values_three_levels():
    head = SemSegFPNHead(
        {
            "p2": ShapeSpec(channels=2, stride=4),
            "p3": ShapeSpec(channels=2, stride=8),
            "p4": ShapeSpec(channels=2, stride=16),
        },
        num_classes=2,
        conv_dims=2,
        common_stride=4,
    )
    fill_linspace(head)
    features = {
        "p2": torch.linspace(0.0, 1.0, 32).reshape(1, 2, 4, 4),
        "p3": torch.linspace(-1.0, 1.0, 8).reshape(1, 2, 2, 2),
        "p4": torch.full((1, 2, 1, 1), 0.5),
    }
    with torch.no_grad():
        out = head.layers(features)
    assert out.shape == (1, 2, 4, 4)
    assert out.dtype == torch.float32
    expected = torch.tensor(PINNED_THREE_LEVELS)
    assert torch.allclose(out, expected, atol=1e-3)


PINNED_THREE_LEVELS = [
    [
        [
            [-5.4211, -5.7757, -5.7954, -5.3524],
            [-5.7757, -6.3331, -6.3749, -5.6935],
            [-5.8828, -6.5581, -6.6, -5.7712],
            [-5.2347, -5.6286, -5.6262, -5.0972],
        ],
        [
            [13.1857, 14.2494, 14.3086, 12.9797],
            [14.2496, 15.9216, 16.0472, 14.003],
            [14.571, 16.5969, 16.7225, 14.2359],
            [12.6266, 13.8083, 13.8011, 12.2141],
        ],
    ]
]


def test_forward_eval_upsamples_by_common_stride():
    head = single_level_head(common_stride=4)
    fill_linspace(head)
    head.eval()
    features = {"p2": torch.linspace(-1.0, 1.0, 2 * 2 * 3 * 2).reshape(2, 2, 3, 2)}
    with torch.no_grad():
        logits, losses = head(features)
        low = head.layers(features)
    assert losses == {}
    assert logits.shape == (2, 2, 12, 8)
    reference = F.interpolate(low, scale_factor=4, mode="bilinear", align_corners=False)
    assert torch.allclose(logits, reference, atol=1e-6)
    # targets are not used outside training
    with torch.no_grad():
        logits_with_targets, losses_with_targets = head(
            features, torch.zeros(2, 12, 8, dtype=torch.long)
        )
    assert losses_with_targets == {}
    assert torch.equal(logits_with_targets, logits)


def test_forward_eval_with_common_stride_two():
    head = SemSegFPNHead(
        {"res1": ShapeSpec(channels=1, stride=2)}, num_classes=4, conv_dims=2, common_stride=2
    )
    head.eval()
    with torch.no_grad():
        logits, losses = head({"res1": torch.zeros(1, 1, 5, 3)})
    assert logits.shape == (1, 4, 10, 6)
    assert losses == {}


def test_forward_training_returns_only_losses():
    head = single_level_head(common_stride=4)
    fill_linspace(head)
    assert head.training
    features = {"p2": torch.linspace(-1.0, 1.0, 16).reshape(1, 2, 2, 4)}
    targets = (torch.arange(8 * 16).reshape(1, 8, 16) % 2).long()
    result, losses = head(features, targets)
    assert result is None
    assert sorted(losses) == ["loss_sem_seg"]
    loss = losses["loss_sem_seg"]
    assert loss.shape == ()
    assert loss.requires_grad
    with torch.no_grad():
        low = head.layers(features)
        reference = F.cross_entropy(
            F.interpolate(low, scale_factor=4, mode="bilinear", align_corners=False), targets
        )
    assert loss.item() == pytest.approx(reference.item(), abs=1e-5)
    direct = head.losses(low, targets)
    assert sorted(direct) == ["loss_sem_seg"]
    assert direct["loss_sem_seg"].item() == pytest.approx(loss.item(), abs=1e-6)
    # after eval() the same head returns predictions and no loss, after train() losses again
    head.eval()
    with torch.no_grad():
        logits, no_losses = head(features, targets)
    assert logits.shape == (1, 2, 8, 16)
    assert no_losses == {}
    head.train()
    result, losses = head(features, targets)
    assert result is None
    assert losses["loss_sem_seg"].item() == pytest.approx(loss.item(), abs=1e-6)


def test_losses_uniform_logits_give_log_of_classes():
    head = single_level_head(num_classes=3, common_stride=2)
    predictions = torch.zeros(1, 3, 2, 2)
    targets = torch.tensor([[[0, 1, 2, 0], [1, 2, 0, 1], [2, 0, 1, 2], [0, 1, 2, 0]]])
    losses = head.losses(predictions, targets)
    assert sorted(losses) == ["loss_sem_seg"]
    assert losses["loss_sem_seg"].item() == pytest.approx(math.log(3.0), abs=1e-6)


def test_losses_scale_with_loss_weight():
    predictions = torch.zeros(1, 3, 2, 2)
    targets = torch.zeros(1, 4, 4, dtype=torch.long)
    default = single_level_head(num_classes=3, common_stride=2)
    weighted = single_level_head(num_classes=3, common_stride=2, loss_weight=2.5)
    zero = single_level_head(num_classes=3, common_stride=2, loss_weight=0.0)
    assert default.losses(predictions, targets)["loss_sem_seg"].item() == pytest.approx(
        math.log(3.0), abs=1e-6
    )
    assert weighted.losses(predictions, targets)["loss_sem_seg"].item() == pytest.approx(
        2.5 * math.log(3.0), abs=1e-6
    )
    assert zero.losses(predictions, targets)["loss_sem_seg"].item() == 0.0


def test_losses_mean_over_pixels_and_ignore_value():
    # logits constant per class: [0, ln 3] -> p(class 1) = 0.75, p(class 0) = 0.25
    predictions = torch.zeros(1, 2, 1, 2)
    predictions[:, 1] = math.log(3.0)
    targets = torch.tensor([[[1, 1, 0, 0], [1, 1, 1, 1]]])
    head = single_level_head(common_stride=2)
    loss = head.losses(predictions, targets)["loss_sem_seg"].item()
    expected = (6 * -math.log(0.75) + 2 * -math.log(0.25)) / 8
    assert loss == pytest.approx(expected, abs=1e-6)

    # the default ignore value is -1: those pixels are left out of the mean
    targets_default_ignore = torch.tensor([[[1, 1, -1, -1], [1, 1, 1, 1]]])
    loss = head.losses(predictions, targets_default_ignore)["loss_sem_seg"].item()
    assert loss == pytest.approx(-math.log(0.75), abs=1e-6)

    # a configured ignore value
    head255 = single_level_head(common_stride=2, ignore_value=255)
    targets_255 = torch.tensor([[[1, 1, 0, 255], [255, 255, 255, 255]]])
    loss = head255.losses(predictions, targets_255)["loss_sem_seg"].item()
    expected = (2 * -math.log(0.75) + -math.log(0.25)) / 3
    assert loss == pytest.approx(expected, abs=1e-6)


def test_losses_upsample_predictions_to_target_resolution():
    head = single_level_head(common_stride=2)
    # one column prefers class 0, the other class 1; x2 bilinear upsampling blends between them
    predictions = torch.tensor([[[[4.0, 0.0]], [[0.0, 4.0]]]])
    targets = torch.zeros(1, 2, 4, dtype=torch.long)
    loss = head.losses(predictions, targets)["loss_sem_seg"].item()
    # upsampled class-0 logits along x: 4, 3, 1, 0 and class-1 logits: 0, 1, 3, 4
    per_column = [math.log(1 + math.exp(-d)) for d in (4.0, 2.0, -2.0, -4.0)]
    assert loss == pytest.approx(sum(per_column) / 4, abs=1e-5)


def test_losses_cast_predictions_to_float32():
    head = single_level_head(common_stride=2)
    predictions = torch.zeros(1, 2, 1, 1, dtype=torch.float64)
    targets = torch.zeros(1, 2, 2, dtype=torch.long)
    loss = head.losses(predictions, targets)["loss_sem_seg"]
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx(math.log(2.0), abs=1e-6)


def small_cfg():
    cfg = get_cfg()
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 5
    cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM = 32
    cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE = 4
    cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES = ["p2", "p3"]
    return cfg


def test_registry_is_shared_and_holds_the_fpn_head():
    assert SEM_SEG_HEADS_REGISTRY.get("SemSegFPNHead") == SemSegFPNHead
    assert modeling.SEM_SEG_HEADS_REGISTRY.get("SemSegFPNHead") == SemSegFPNHead
    assert meta_arch.SEM_SEG_HEADS_REGISTRY.get("SemSegFPNHead") == SemSegFPNHead
    with pytest.raises(KeyError):
        SEM_SEG_HEADS_REGISTRY.get("NanolizeNoSuchSemSegHead")


def test_build_sem_seg_head_from_default_name():
    cfg = small_cfg()
    input_shape = {
        "p2": ShapeSpec(channels=3, stride=4),
        "p3": ShapeSpec(channels=3, stride=8),
        "p4": ShapeSpec(channels=3, stride=16),
    }
    for build in (build_sem_seg_head, modeling.build_sem_seg_head, meta_arch.build_sem_seg_head):
        head = build(cfg, input_shape)
        assert isinstance(head, SemSegFPNHead)
        # only cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES are used, with GN by default
        assert shapes_of(head) == {
            "p2.0.weight": (32, 3, 3, 3),
            "p2.0.norm.weight": (32,),
            "p2.0.norm.bias": (32,),
            "p3.0.weight": (32, 3, 3, 3),
            "p3.0.norm.weight": (32,),
            "p3.0.norm.bias": (32,),
            "predictor.weight": (5, 32, 1, 1),
            "predictor.bias": (5,),
        }
    head.eval()
    with torch.no_grad():
        logits, losses = head({"p2": torch.zeros(1, 3, 4, 6), "p3": torch.zeros(1, 3, 2, 3)})
    assert logits.shape == (1, 5, 16, 24)
    assert losses == {}


def test_from_config_reads_head_options():
    cfg = small_cfg()
    cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES = ["p3"]
    cfg.MODEL.SEM_SEG_HEAD.NORM = ""
    cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE = 2
    cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM = 6
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 3
    cfg.MODEL.SEM_SEG_HEAD.LOSS_WEIGHT = 0.5
    cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE = 7
    input_shape = {"p2": ShapeSpec(channels=4, stride=4), "p3": ShapeSpec(channels=2, stride=8)}
    head = SemSegFPNHead(cfg, input_shape)
    # stride 8 against common stride 2: two convs, each followed by an upsampling
    assert shapes_of(head) == {
        "p3.0.weight": (6, 2, 3, 3),
        "p3.0.bias": (6,),
        "p3.2.weight": (6, 6, 3, 3),
        "p3.2.bias": (6,),
        "predictor.weight": (3, 6, 1, 1),
        "predictor.bias": (3,),
    }
    with torch.no_grad():
        low = head.layers({"p3": torch.zeros(1, 2, 2, 3)})
    assert low.shape == (1, 3, 8, 12)
    # loss weight 0.5 and ignore value 7 come from the config
    predictions = torch.zeros(1, 3, 1, 1)
    targets = torch.tensor([[[0, 7], [7, 7]]])
    loss = head.losses(predictions, targets)["loss_sem_seg"].item()
    assert loss == pytest.approx(0.5 * math.log(3.0), abs=1e-6)

    built = build_sem_seg_head(cfg, input_shape)
    assert isinstance(built, SemSegFPNHead)
    assert shapes_of(built) == shapes_of(head)


def test_from_config_without_matching_features_is_rejected():
    cfg = small_cfg()
    cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES = ["p7"]
    with pytest.raises(ValueError) as info:
        build_sem_seg_head(cfg, {"p2": ShapeSpec(channels=4, stride=4)})
    assert str(info.value) == "SemSegFPNHead(input_shape=) cannot be empty!"


def nanolize_seg_leaf_recording_head(cfg, input_shape):
    return ("recorded", cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES, sorted(input_shape))


@pytest.fixture(scope="module")
def registered_head_name():
    # registered once, under the function's name
    SEM_SEG_HEADS_REGISTRY.register(nanolize_seg_leaf_recording_head)
    return "nanolize_seg_leaf_recording_head"


def test_build_sem_seg_head_dispatches_on_cfg_name(registered_head_name):
    cfg = small_cfg()
    cfg.MODEL.SEM_SEG_HEAD.NAME = registered_head_name
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 9
    input_shape = {"b": ShapeSpec(channels=1, stride=8), "a": ShapeSpec(channels=1, stride=4)}
    assert build_sem_seg_head(cfg, input_shape) == ("recorded", 9, ["a", "b"])
    assert modeling.build_sem_seg_head(cfg, input_shape) == ("recorded", 9, ["a", "b"])

    cfg.MODEL.SEM_SEG_HEAD.NAME = "NanolizeNoSuchSemSegHead"
    with pytest.raises(KeyError):
        build_sem_seg_head(cfg, input_shape)
