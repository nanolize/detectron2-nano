"""MaskRCNNConvUpsampleHead: architecture, configuration, registry and builder."""
import math

import pytest
import torch
from torch import nn

from detectron2 import modeling
from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling import roi_heads
from detectron2.modeling.roi_heads import (
    ROI_MASK_HEAD_REGISTRY,
    BaseMaskRCNNHead,
    MaskRCNNConvUpsampleHead,
    build_mask_head,
)
from detectron2.modeling.roi_heads import mask_head as mask_head_module
from detectron2.structures import BitMasks, Boxes, Instances
from detectron2.utils.events import EventStorage


def fill_parameters(module, value):
    with torch.no_grad():
        for param in module.parameters():
            param.fill_(value)


def test_layer_names_and_parameter_shapes():
    head = MaskRCNNConvUpsampleHead(
        ShapeSpec(channels=3, height=4, width=4), num_classes=5, conv_dims=[4, 6, 8]
    )
    assert isinstance(head, BaseMaskRCNNHead)
    assert isinstance(head, nn.Sequential)
    assert [name for name, child in head.named_children()] == [
        "mask_fcn1",
        "mask_fcn2",
        "deconv",
        "deconv_relu",
        "predictor",
    ]
    assert len(head) == 5
    assert {k: tuple(v.shape) for k, v in head.state_dict().items()} == {
        "mask_fcn1.weight": (4, 3, 3, 3),
        "mask_fcn1.bias": (4,),
        "mask_fcn2.weight": (6, 4, 3, 3),
        "mask_fcn2.bias": (6,),
        "deconv.weight": (6, 8, 2, 2),
        "deconv.bias": (8,),
        "predictor.weight": (5, 8, 1, 1),
        "predictor.bias": (5,),
    }
    assert isinstance(head.deconv, nn.ConvTranspose2d)
    assert isinstance(head.deconv_relu, nn.ReLU)
    assert isinstance(head.predictor, nn.Conv2d)
    assert head.loss_weight == 1.0
    assert head.vis_period == 0


def test_single_conv_dim_has_only_deconv_and_predictor():
    head = MaskRCNNConvUpsampleHead(ShapeSpec(channels=2), num_classes=1, conv_dims=[3])
    assert [name for name, child in head.named_children()] == [
        "deconv",
        "deconv_relu",
        "predictor",
    ]
    assert {k: tuple(v.shape) for k, v in head.state_dict().items()} == {
        "deconv.weight": (2, 3, 2, 2),
        "deconv.bias": (3,),
        "predictor.weight": (1, 3, 1, 1),
        "predictor.bias": (1,),
    }


def test_empty_conv_dims_is_rejected():
    with pytest.raises(AssertionError, match="conv_dims have to be non-empty!"):
        MaskRCNNConvUpsampleHead(ShapeSpec(channels=2), num_classes=1, conv_dims=[])


def test_missing_required_arguments_are_rejected():
    with pytest.raises(TypeError):
        MaskRCNNConvUpsampleHead(ShapeSpec(channels=2), conv_dims=[3])
    with pytest.raises(TypeError):
        MaskRCNNConvUpsampleHead(ShapeSpec(channels=2), num_classes=1)


def test_extra_keyword_arguments_reach_the_base_head():
    head = MaskRCNNConvUpsampleHead(
        ShapeSpec(channels=2), num_classes=1, conv_dims=[3], loss_weight=0.5, vis_period=4
    )
    assert head.loss_weight == 0.5
    assert head.vis_period == 4


def test_initialization_of_biases_and_predictor():
    torch.manual_seed(0)
    head = MaskRCNNConvUpsampleHead(ShapeSpec(channels=4), num_classes=3, conv_dims=[64, 64])
    state = head.state_dict()
    for name in ["mask_fcn1.bias", "deconv.bias", "predictor.bias"]:
        assert torch.count_nonzero(state[name]).item() == 0
    # predictor weights are drawn with std 0.001; the others are much larger (MSRA fill)
    assert 0 < state["predictor.weight"].abs().max().item() < 0.01
    assert state["mask_fcn1.weight"].abs().max().item() > 0.01
    assert state["deconv.weight"].abs().max().item() > 0.01


def test_conv_norm_adds_norm_layers_and_drops_conv_bias():
    head = MaskRCNNConvUpsampleHead(
        ShapeSpec(channels=4), num_classes=2, conv_dims=[32, 32], conv_norm="GN"
    )
    assert {k: tuple(v.shape) for k, v in head.state_dict().items()} == {
        "mask_fcn1.weight": (32, 4, 3, 3),
        "mask_fcn1.norm.weight": (32,),
        "mask_fcn1.norm.bias": (32,),
        "deconv.weight": (32, 32, 2, 2),
        "deconv.bias": (32,),
        "predictor.weight": (2, 32, 1, 1),
        "predictor.bias": (2,),
    }
    assert isinstance(head.mask_fcn1.norm, nn.GroupNorm)
    out = head.layers(torch.zeros(2, 4, 3, 3))
    assert out.shape == (2, 2, 6, 6)


def test_layers_doubles_resolution_and_outputs_one_channel_per_class():
    head = MaskRCNNConvUpsampleHead(ShapeSpec(channels=3), num_classes=5, conv_dims=[4, 4])
    assert head.layers(torch.zeros(2, 3, 7, 5)).shape == (2, 5, 14, 10)
    assert head.layers(torch.zeros(0, 3, 7, 7)).shape == (0, 5, 14, 14)
    assert head.layers(torch.zeros(1, 3, 1, 1)).shape == (1, 5, 2, 2)


def test_layers_values_with_constant_weights_deconv_only():
    head = MaskRCNNConvUpsampleHead(ShapeSpec(channels=1), num_classes=2, conv_dims=[1])
    fill_parameters(head, 0.5)
    x = torch.tensor([[[[2.0, -4.0]]]])
    out = head.layers(x)
    # deconv (k=2, s=2): every input pixel becomes a 2x2 block 0.5 * x + 0.5 (1.5 and
    # -1.5), then ReLU (1.5 and 0), then the 1x1 predictor 0.5 * y + 0.5
    expected_row = [1.25, 1.25, 0.5, 0.5]
    assert out.shape == (1, 2, 2, 4)
    for cls in range(2):
        rows = out[0, cls].tolist()
        assert len(rows) == 2
        assert rows[0] == pytest.approx(expected_row, abs=1e-6)
        assert rows[1] == pytest.approx(expected_row, abs=1e-6)


def test_layers_values_with_constant_weights_conv_stack():
    head = MaskRCNNConvUpsampleHead(ShapeSpec(channels=1), num_classes=1, conv_dims=[2, 3])
    fill_parameters(head, 0.25)
    out = head.layers(torch.tensor([[[[2.0]]]]))
    # conv3x3 on a 1x1 map: 0.25 * 2 + 0.25 = 0.75 in each of 2 channels (ReLU keeps it)
    # deconv: 2 * 0.25 * 0.75 + 0.25 = 0.625 in each of 3 channels
    # predictor: 3 * 0.25 * 0.625 + 0.25 = 0.71875
    assert out.shape == (1, 1, 2, 2)
    assert out.flatten().tolist() == pytest.approx([0.71875] * 4, abs=1e-6)

    negative = head.layers(torch.tensor([[[[-8.0]]]]))
    # conv output -1.75 is clipped by ReLU: deconv gives its bias 0.25
    # predictor: 3 * 0.25 * 0.25 + 0.25 = 0.4375
    assert negative.flatten().tolist() == pytest.approx([0.4375] * 4, abs=1e-6)


def test_forward_training_with_zero_weights_gives_log_two():
    head = MaskRCNNConvUpsampleHead(ShapeSpec(channels=2), num_classes=3, conv_dims=[2, 2])
    fill_parameters(head, 0.0)
    gt = torch.zeros(4, 4, dtype=torch.bool)
    gt[:2] = True
    instances = Instances(
        (4, 4),
        proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0]])),
        gt_masks=BitMasks(gt[None]),
        gt_classes=torch.tensor([2]),
    )
    with EventStorage() as storage:
        losses = head(torch.ones(1, 2, 2, 2), [instances])
        latest = storage.latest()
    assert sorted(losses) == ["loss_mask"]
    assert losses["loss_mask"].item() == pytest.approx(math.log(2.0), abs=1e-6)
    # logits 0 are "background" predictions: half of the 16 pixels are right
    assert latest["mask_rcnn/accuracy"][0] == pytest.approx(0.5)
    assert latest["mask_rcnn/false_negative"][0] == pytest.approx(1.0)
    assert latest["mask_rcnn/false_positive"][0] == pytest.approx(0.0)


def test_forward_training_loss_backpropagates_to_parameters():
    torch.manual_seed(3)
    head = MaskRCNNConvUpsampleHead(ShapeSpec(channels=2), num_classes=1, conv_dims=[2, 2])
    gt = torch.ones(4, 4, dtype=torch.bool)
    instances = Instances(
        (4, 4),
        proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0]])),
        gt_masks=BitMasks(gt[None]),
        gt_classes=torch.tensor([0]),
    )
    with EventStorage():
        losses = head(torch.ones(1, 2, 2, 2), [instances])
    losses["loss_mask"].backward()
    assert head.predictor.bias.grad is not None
    # d/db of mean BCE(target=1) is mean(sigmoid(logit) - 1), which is negative
    assert head.predictor.bias.grad.item() < 0


def test_forward_inference_with_constant_weights():
    head = MaskRCNNConvUpsampleHead(ShapeSpec(channels=1), num_classes=2, conv_dims=[1])
    fill_parameters(head, 0.5)
    with torch.no_grad():
        head.predictor.bias.copy_(torch.tensor([0.0, -1.0]))
    head.eval()
    x = torch.tensor([[[[2.0]]], [[[0.0]]], [[[-4.0]]]])
    first = Instances((4, 4), pred_classes=torch.tensor([0, 1]))
    second = Instances((4, 4), pred_classes=torch.tensor([1]))
    out = head(x, [first, second])
    assert [tuple(i.pred_masks.shape) for i in out] == [(2, 1, 2, 2), (1, 1, 2, 2)]
    # deconv outputs: 1.5, 0.5, 0 (after ReLU); predictor: 0.5 * y + bias[class]
    sigmoid = lambda v: 1 / (1 + math.exp(-v))  # noqa: E731
    assert out[0].pred_masks[0].flatten().tolist() == pytest.approx([sigmoid(0.75)] * 4, abs=1e-6)
    assert out[0].pred_masks[1].flatten().tolist() == pytest.approx([sigmoid(-0.75)] * 4, abs=1e-6)
    assert out[1].pred_masks[0].flatten().tolist() == pytest.approx([sigmoid(-1.0)] * 4, abs=1e-6)


def test_from_config_default_values():
    cfg = get_cfg()
    shape = ShapeSpec(channels=256, height=14, width=14)
    assert MaskRCNNConvUpsampleHead.from_config(cfg, shape) == {
        "vis_period": 0,
        "conv_dims": [256],
        "conv_norm": "",
        "input_shape": shape,
        "num_classes": 80,
    }


def test_from_config_custom_values():
    cfg = get_cfg()
    cfg.VIS_PERIOD = 3
    cfg.MODEL.ROI_MASK_HEAD.CONV_DIM = 8
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 2
    cfg.MODEL.ROI_MASK_HEAD.NORM = "GN"
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 7
    shape = ShapeSpec(channels=5)
    assert MaskRCNNConvUpsampleHead.from_config(cfg, shape) == {
        "vis_period": 3,
        "conv_dims": [8, 8, 8],
        "conv_norm": "GN",
        "input_shape": shape,
        "num_classes": 7,
    }
    cfg.MODEL.ROI_MASK_HEAD.CLS_AGNOSTIC_MASK = True
    assert MaskRCNNConvUpsampleHead.from_config(cfg, shape)["num_classes"] == 1


def test_construction_from_cfg():
    cfg = get_cfg()
    cfg.MODEL.ROI_MASK_HEAD.CONV_DIM = 4
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 3
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 6
    cfg.VIS_PERIOD = 11
    head = MaskRCNNConvUpsampleHead(cfg, ShapeSpec(channels=2))
    assert [name for name, child in head.named_children()] == [
        "mask_fcn1",
        "mask_fcn2",
        "mask_fcn3",
        "deconv",
        "deconv_relu",
        "predictor",
    ]
    assert head.vis_period == 11
    assert tuple(head.mask_fcn1.weight.shape) == (4, 2, 3, 3)
    assert head.layers(torch.zeros(1, 2, 3, 3)).shape == (1, 6, 6, 6)
    # explicit keyword arguments override what the config says
    overridden = MaskRCNNConvUpsampleHead(cfg, ShapeSpec(channels=2), num_classes=2)
    assert overridden.layers(torch.zeros(1, 2, 3, 3)).shape == (1, 2, 6, 6)


@pytest.mark.parametrize("build", [build_mask_head, modeling.build_mask_head,
                                   mask_head_module.build_mask_head])
def test_build_mask_head_uses_configured_name(build):
    cfg = get_cfg()
    assert cfg.MODEL.ROI_MASK_HEAD.NAME == "MaskRCNNConvUpsampleHead"
    cfg.MODEL.ROI_MASK_HEAD.CONV_DIM = 4
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 1
    cfg.MODEL.ROI_MASK_HEAD.CLS_AGNOSTIC_MASK = True
    head = build(cfg, ShapeSpec(channels=3))
    assert isinstance(head, MaskRCNNConvUpsampleHead)
    assert isinstance(head, modeling.BaseMaskRCNNHead)
    assert isinstance(head, mask_head_module.MaskRCNNConvUpsampleHead)
    assert isinstance(head, mask_head_module.BaseMaskRCNNHead)
    assert [name for name, child in head.named_children()] == [
        "mask_fcn1",
        "deconv",
        "deconv_relu",
        "predictor",
    ]
    assert head.layers(torch.zeros(2, 3, 2, 2)).shape == (2, 1, 4, 4)


def test_build_mask_head_unknown_name():
    cfg = get_cfg()
    cfg.MODEL.ROI_MASK_HEAD.NAME = "NoSuchMaskHead"
    with pytest.raises(KeyError):
        build_mask_head(cfg, ShapeSpec(channels=3))


def test_registry_holds_the_head_and_accepts_custom_heads():
    assert "MaskRCNNConvUpsampleHead" in ROI_MASK_HEAD_REGISTRY
    assert "MaskRCNNConvUpsampleHead" in modeling.ROI_MASK_HEAD_REGISTRY
    assert "MaskRCNNConvUpsampleHead" in mask_head_module.ROI_MASK_HEAD_REGISTRY
    assert "MaskRCNNConvUpsampleHead" in roi_heads.ROI_MASK_HEAD_REGISTRY
    cfg = get_cfg()
    cfg.MODEL.ROI_MASK_HEAD.CONV_DIM = 4
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 0
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2
    registered = ROI_MASK_HEAD_REGISTRY.get("MaskRCNNConvUpsampleHead")
    head = registered(cfg, ShapeSpec(channels=3))
    assert isinstance(head, MaskRCNNConvUpsampleHead)
    assert head.layers(torch.zeros(1, 3, 2, 2)).shape == (1, 2, 4, 4)
