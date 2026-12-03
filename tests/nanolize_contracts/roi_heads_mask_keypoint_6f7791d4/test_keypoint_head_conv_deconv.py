"""KRCNNConvDeconvUpsampleHead: architecture, configuration, registry and builder."""
import math

import pytest
import torch
from torch import nn

from detectron2 import modeling
from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling import roi_heads
from detectron2.modeling.roi_heads import (
    ROI_KEYPOINT_HEAD_REGISTRY,
    BaseKeypointRCNNHead,
    KRCNNConvDeconvUpsampleHead,
    build_keypoint_head,
)
from detectron2.modeling.roi_heads import keypoint_head as keypoint_head_module
from detectron2.structures import Boxes, Instances, Keypoints
from detectron2.utils.events import EventStorage


def fill_parameters(module, value):
    with torch.no_grad():
        for param in module.parameters():
            param.fill_(value)


def test_layer_names_and_parameter_shapes():
    head = KRCNNConvDeconvUpsampleHead(
        ShapeSpec(channels=3, height=4, width=4), num_keypoints=5, conv_dims=(4, 6)
    )
    assert isinstance(head, BaseKeypointRCNNHead)
    assert isinstance(head, nn.Sequential)
    assert [name for name, child in head.named_children()] == [
        "conv_fcn1",
        "conv_fcn_relu1",
        "conv_fcn2",
        "conv_fcn_relu2",
        "score_lowres",
    ]
    assert {k: tuple(v.shape) for k, v in head.state_dict().items()} == {
        "conv_fcn1.weight": (4, 3, 3, 3),
        "conv_fcn1.bias": (4,),
        "conv_fcn2.weight": (6, 4, 3, 3),
        "conv_fcn2.bias": (6,),
        "score_lowres.weight": (6, 5, 4, 4),
        "score_lowres.bias": (5,),
    }
    assert isinstance(head.conv_fcn1, nn.Conv2d)
    assert isinstance(head.conv_fcn_relu1, nn.ReLU)
    assert isinstance(head.score_lowres, nn.ConvTranspose2d)
    assert head.up_scale == 2.0
    assert head.num_keypoints == 5
    assert head.loss_weight == 1.0
    assert head.loss_normalizer == 1.0


def test_no_conv_dims_leaves_only_the_deconv():
    head = KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=3), num_keypoints=2, conv_dims=())
    assert [name for name, child in head.named_children()] == ["score_lowres"]
    assert {k: tuple(v.shape) for k, v in head.state_dict().items()} == {
        "score_lowres.weight": (3, 2, 4, 4),
        "score_lowres.bias": (2,),
    }
    assert head.layers(torch.zeros(1, 3, 2, 3)).shape == (1, 2, 8, 12)


def test_missing_required_arguments_are_rejected():
    with pytest.raises(TypeError):
        KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=3), conv_dims=(4,))
    with pytest.raises(TypeError):
        KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=3), num_keypoints=2)


def test_extra_keyword_arguments_reach_the_base_head():
    head = KRCNNConvDeconvUpsampleHead(
        ShapeSpec(channels=3),
        num_keypoints=2,
        conv_dims=(4,),
        loss_weight=0.5,
        loss_normalizer="visible",
    )
    assert head.loss_weight == 0.5
    assert head.loss_normalizer == "visible"
    with pytest.raises(AssertionError):
        KRCNNConvDeconvUpsampleHead(
            ShapeSpec(channels=3), num_keypoints=2, conv_dims=(4,), loss_normalizer=3
        )


def test_initialization_zero_biases_random_weights():
    torch.manual_seed(0)
    head = KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=4), num_keypoints=3, conv_dims=(8, 8))
    state = head.state_dict()
    for name in ["conv_fcn1.bias", "conv_fcn2.bias", "score_lowres.bias"]:
        assert torch.count_nonzero(state[name]).item() == 0
    for name in ["conv_fcn1.weight", "conv_fcn2.weight", "score_lowres.weight"]:
        assert state[name].abs().max().item() > 0.01
        assert state[name].std().item() > 0.01


def test_layers_upsamples_four_times_with_one_channel_per_keypoint():
    head = KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=3), num_keypoints=5, conv_dims=(4, 4))
    assert head.layers(torch.zeros(2, 3, 7, 5)).shape == (2, 5, 28, 20)
    assert head.layers(torch.zeros(1, 3, 1, 1)).shape == (1, 5, 4, 4)
    assert head.layers(torch.zeros(1, 3, 14, 14)).shape == (1, 5, 56, 56)


def test_layers_values_with_constant_weights():
    head = KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=1), num_keypoints=3, conv_dims=(2,))
    fill_parameters(head, 0.25)
    out = head.layers(torch.tensor([[[[2.0]]]]))
    # conv3x3 on a 1x1 map: 0.25 * 2 + 0.25 = 0.75 in each of 2 channels (ReLU keeps it)
    # deconv (k=4, s=2, p=1): one tap per input channel: 2 * 0.25 * 0.75 + 0.25 = 0.625
    # bilinear upsampling of a constant map keeps the constant
    assert out.shape == (1, 3, 4, 4)
    assert out.flatten().tolist() == pytest.approx([0.625] * 48, abs=1e-6)

    negative = head.layers(torch.tensor([[[[-8.0]]]]))
    # conv output -1.75 is clipped by ReLU: only the deconv bias is left
    assert negative.flatten().tolist() == pytest.approx([0.25] * 48, abs=1e-6)


def test_layers_deconv_then_bilinear_interpolation():
    head = KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=1), num_keypoints=1, conv_dims=())
    head.load_state_dict(
        {
            "score_lowres.weight": torch.arange(16.0).reshape(1, 1, 4, 4),
            "score_lowres.bias": torch.tensor([1.0]),
        }
    )
    out = head.layers(torch.tensor([[[[1.0]]]]))
    # the deconv turns the single pixel into the central 2x2 block of the kernel plus
    # bias, [[6, 7], [10, 11]]; x2 bilinear upsampling (align_corners=False) follows
    assert out.shape == (1, 1, 4, 4)
    expected = [
        [6.0, 6.25, 6.75, 7.0],
        [7.0, 7.25, 7.75, 8.0],
        [9.0, 9.25, 9.75, 10.0],
        [10.0, 10.25, 10.75, 11.0],
    ]
    rows = out[0, 0].tolist()
    assert len(rows) == 4
    for row, expected_row in zip(rows, expected):
        assert row == pytest.approx(expected_row, abs=1e-5)


def test_forward_training_with_zero_weights_gives_uniform_cross_entropy():
    head = KRCNNConvDeconvUpsampleHead(
        ShapeSpec(channels=2), num_keypoints=2, conv_dims=(2,), loss_normalizer="visible"
    )
    fill_parameters(head, 0.0)
    instances = Instances(
        (8, 8),
        proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, 8.0, 8.0]])),
        gt_keypoints=Keypoints(torch.tensor([[[1.0, 2.0, 2.0], [7.0, 7.0, 1.0]]])),
    )
    with EventStorage():
        losses = head(torch.ones(1, 2, 2, 2), [instances])
    assert sorted(losses) == ["loss_keypoint"]
    # 2x2 features become an 8x8 heatmap: uniform over 64 cells
    assert losses["loss_keypoint"].item() == pytest.approx(math.log(64.0), abs=1e-5)


def test_forward_training_loss_backpropagates_to_parameters():
    torch.manual_seed(5)
    head = KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=2), num_keypoints=1, conv_dims=(2,))
    instances = Instances(
        (8, 8),
        proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, 8.0, 8.0]])),
        gt_keypoints=Keypoints(torch.tensor([[[1.0, 2.0, 2.0]]])),
    )
    with EventStorage():
        losses = head(torch.ones(1, 2, 2, 2), [instances])
    assert losses["loss_keypoint"].item() > 0
    losses["loss_keypoint"].backward()
    assert head.conv_fcn1.weight.grad is not None
    assert head.score_lowres.weight.grad.abs().sum().item() > 0


def test_forward_inference_with_constant_weights():
    head = KRCNNConvDeconvUpsampleHead(ShapeSpec(channels=1), num_keypoints=2, conv_dims=())
    fill_parameters(head, 0.5)
    head.eval()
    x = torch.tensor([[[[2.0]]], [[[4.0]]]])
    first = Instances((8, 8), pred_boxes=Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0]])))
    second = Instances((8, 8), pred_boxes=Boxes(torch.tensor([[4.0, 2.0, 8.0, 6.0]])))
    out = head(x, [first, second])
    assert len(out) == 2
    assert out[0].pred_keypoint_heatmaps.shape == (1, 2, 4, 4)
    assert out[0].pred_keypoint_heatmaps.flatten().tolist() == pytest.approx([1.5] * 32, abs=1e-6)
    assert out[1].pred_keypoint_heatmaps.flatten().tolist() == pytest.approx([2.5] * 32, abs=1e-6)
    # a flat heatmap: the first cell of the box wins with score 1/16
    assert out[0].pred_keypoints.shape == (1, 2, 3)
    assert out[0].pred_keypoints[0, 0].tolist() == pytest.approx([0.5, 0.5, 1 / 16], abs=1e-5)
    assert out[1].pred_keypoints[0, 1].tolist() == pytest.approx([4.5, 2.5, 1 / 16], abs=1e-5)


def test_from_config_default_values():
    cfg = get_cfg()
    shape = ShapeSpec(channels=256, height=14, width=14)
    assert KRCNNConvDeconvUpsampleHead.from_config(cfg, shape) == {
        "loss_weight": 1.0,
        "num_keypoints": 17,
        "loss_normalizer": "visible",
        "input_shape": shape,
        "conv_dims": (512,) * 8,
    }


def test_from_config_custom_values():
    cfg = get_cfg()
    cfg.MODEL.ROI_KEYPOINT_HEAD.CONV_DIMS = (4, 6)
    cfg.MODEL.ROI_KEYPOINT_HEAD.NUM_KEYPOINTS = 3
    cfg.MODEL.ROI_KEYPOINT_HEAD.LOSS_WEIGHT = 0.5
    cfg.MODEL.ROI_KEYPOINT_HEAD.NORMALIZE_LOSS_BY_VISIBLE_KEYPOINTS = False
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 16
    cfg.MODEL.ROI_HEADS.POSITIVE_FRACTION = 0.25
    shape = ShapeSpec(channels=5)
    assert KRCNNConvDeconvUpsampleHead.from_config(cfg, shape) == {
        "loss_weight": 0.5,
        "num_keypoints": 3,
        "loss_normalizer": 12.0,
        "input_shape": shape,
        "conv_dims": (4, 6),
    }


def test_construction_from_cfg():
    cfg = get_cfg()
    cfg.MODEL.ROI_KEYPOINT_HEAD.CONV_DIMS = (4, 6, 8)
    cfg.MODEL.ROI_KEYPOINT_HEAD.NUM_KEYPOINTS = 3
    cfg.MODEL.ROI_KEYPOINT_HEAD.LOSS_WEIGHT = 0.5
    head = KRCNNConvDeconvUpsampleHead(cfg, ShapeSpec(channels=2))
    assert [name for name, child in head.named_children()] == [
        "conv_fcn1",
        "conv_fcn_relu1",
        "conv_fcn2",
        "conv_fcn_relu2",
        "conv_fcn3",
        "conv_fcn_relu3",
        "score_lowres",
    ]
    assert head.num_keypoints == 3
    assert head.loss_weight == 0.5
    assert head.loss_normalizer == "visible"
    assert tuple(head.score_lowres.weight.shape) == (8, 3, 4, 4)
    assert head.layers(torch.zeros(1, 2, 3, 3)).shape == (1, 3, 12, 12)
    # explicit keyword arguments override what the config says
    overridden = KRCNNConvDeconvUpsampleHead(cfg, ShapeSpec(channels=2), num_keypoints=4)
    assert overridden.num_keypoints == 4
    assert overridden.layers(torch.zeros(1, 2, 3, 3)).shape == (1, 4, 12, 12)


@pytest.mark.parametrize(
    "build",
    [build_keypoint_head, modeling.build_keypoint_head, keypoint_head_module.build_keypoint_head],
)
def test_build_keypoint_head_uses_configured_name(build):
    cfg = get_cfg()
    assert cfg.MODEL.ROI_KEYPOINT_HEAD.NAME == "KRCNNConvDeconvUpsampleHead"
    cfg.MODEL.ROI_KEYPOINT_HEAD.CONV_DIMS = (4,)
    cfg.MODEL.ROI_KEYPOINT_HEAD.NUM_KEYPOINTS = 2
    head = build(cfg, ShapeSpec(channels=3))
    assert isinstance(head, KRCNNConvDeconvUpsampleHead)
    assert isinstance(head, modeling.BaseKeypointRCNNHead)
    assert isinstance(head, keypoint_head_module.KRCNNConvDeconvUpsampleHead)
    assert isinstance(head, keypoint_head_module.BaseKeypointRCNNHead)
    assert [name for name, child in head.named_children()] == [
        "conv_fcn1",
        "conv_fcn_relu1",
        "score_lowres",
    ]
    assert head.layers(torch.zeros(2, 3, 2, 2)).shape == (2, 2, 8, 8)


def test_build_keypoint_head_unknown_name():
    cfg = get_cfg()
    cfg.MODEL.ROI_KEYPOINT_HEAD.NAME = "NoSuchKeypointHead"
    with pytest.raises(KeyError):
        build_keypoint_head(cfg, ShapeSpec(channels=3))


def test_registry_holds_the_head():
    assert "KRCNNConvDeconvUpsampleHead" in ROI_KEYPOINT_HEAD_REGISTRY
    assert "KRCNNConvDeconvUpsampleHead" in modeling.ROI_KEYPOINT_HEAD_REGISTRY
    assert "KRCNNConvDeconvUpsampleHead" in keypoint_head_module.ROI_KEYPOINT_HEAD_REGISTRY
    assert "KRCNNConvDeconvUpsampleHead" in roi_heads.ROI_KEYPOINT_HEAD_REGISTRY
    cfg = get_cfg()
    cfg.MODEL.ROI_KEYPOINT_HEAD.CONV_DIMS = ()
    cfg.MODEL.ROI_KEYPOINT_HEAD.NUM_KEYPOINTS = 2
    registered = ROI_KEYPOINT_HEAD_REGISTRY.get("KRCNNConvDeconvUpsampleHead")
    head = registered(cfg, ShapeSpec(channels=3))
    assert isinstance(head, KRCNNConvDeconvUpsampleHead)
    assert head.layers(torch.zeros(1, 3, 2, 2)).shape == (1, 2, 8, 8)
