"""build_trident_resnet_backbone, through tridentnet.trident_backbone and the backbone registry."""
import sys
from pathlib import Path

import pytest
import torch


def project_dir():
    # The TridentNet project is run from its own directory (projects/TridentNet), which
    # is what makes ``tridentnet`` importable for a user.
    for base in list(Path(__file__).resolve().parents) + [Path.cwd()]:
        candidate = base / "projects" / "TridentNet"
        if (candidate / "train_net.py").is_file():
            return candidate
    raise RuntimeError("projects/TridentNet not found")


if str(project_dir()) not in sys.path:
    sys.path.insert(0, str(project_dir()))

from detectron2.config import CfgNode, get_cfg  # noqa: E402
from detectron2.layers import FrozenBatchNorm2d, ShapeSpec  # noqa: E402
from detectron2.modeling import BACKBONE_REGISTRY, ResNet, build_backbone  # noqa: E402
from detectron2.modeling.backbone import BottleneckBlock, build_resnet_backbone  # noqa: E402
from detectron2.modeling.backbone.resnet import DeformBottleneckBlock  # noqa: E402
from tridentnet.trident_backbone import (  # noqa: E402
    TridentBottleneckBlock,
    build_trident_resnet_backbone,
)


def make_cfg(num_branch=3, dilations=(1, 2, 3), stage="res4", test_branch_idx=1, **resnets):
    cfg = get_cfg()
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.TRIDENT = CfgNode()
    cfg.MODEL.TRIDENT.NUM_BRANCH = num_branch
    cfg.MODEL.TRIDENT.BRANCH_DILATIONS = list(dilations)
    cfg.MODEL.TRIDENT.TRIDENT_STAGE = stage
    cfg.MODEL.TRIDENT.TEST_BRANCH_IDX = test_branch_idx
    # a narrow network keeps the forward passes small
    cfg.MODEL.RESNETS.STEM_OUT_CHANNELS = 4
    cfg.MODEL.RESNETS.WIDTH_PER_GROUP = 2
    cfg.MODEL.RESNETS.RES2_OUT_CHANNELS = 8
    for key, value in resnets.items():
        cfg.MODEL.RESNETS[key] = value
    return cfg


def build(cfg, channels=3):
    return build_trident_resnet_backbone(cfg, ShapeSpec(channels=channels))


def stage_blocks(backbone, name):
    return list(getattr(backbone, name).children())


def refill(model, seed=0):
    """Seed-determined weights and statistics, loaded through load_state_dict."""
    gen = torch.Generator().manual_seed(seed)
    state = {}
    for key, value in model.state_dict().items():
        if not value.dtype.is_floating_point:
            state[key] = value.clone()
        elif key.endswith("running_var"):
            state[key] = torch.rand(value.shape, generator=gen) + 0.5
        elif key.endswith("norm.weight"):
            state[key] = torch.rand(value.shape, generator=gen) + 0.5
        elif value.dim() == 4:
            fan_in = value.shape[1] * value.shape[2] * value.shape[3]
            state[key] = torch.randn(value.shape, generator=gen) * (2.0 / fan_in) ** 0.5
        else:
            state[key] = torch.randn(value.shape, generator=gen) * 0.1
    model.load_state_dict(state)
    return state


def images(n=2, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 64, 64, generator=gen)


def test_default_r50_has_trident_blocks_in_res4_only():
    backbone = build(make_cfg())
    assert isinstance(backbone, ResNet)
    assert sorted(name for name, _ in backbone.named_children()) == ["res2", "res3", "res4", "stem"]
    assert [len(stage_blocks(backbone, n)) for n in ("res2", "res3", "res4")] == [3, 4, 6]
    for name in ("res2", "res3"):
        blocks = stage_blocks(backbone, name)
        assert all(isinstance(b, BottleneckBlock) for b in blocks)
        assert not any(isinstance(b, TridentBottleneckBlock) for b in blocks)
    res4 = stage_blocks(backbone, "res4")
    assert all(isinstance(b, TridentBottleneckBlock) for b in res4)
    assert [b.concat_output for b in res4] == [False] * 5 + [True]
    assert [b.num_branch for b in res4] == [3] * 6
    assert [b.test_branch_idx for b in res4] == [1] * 6
    assert [b.stride for b in res4] == [2, 1, 1, 1, 1, 1]
    assert [b.in_channels for b in res4] == [16, 32, 32, 32, 32, 32]
    assert [b.out_channels for b in res4] == [32] * 6
    assert tuple(res4[0].state_dict()["conv2.weight"].shape) == (8, 8, 3, 3)


def test_output_shape_reports_res4_at_stride_16():
    backbone = build(make_cfg())
    shape = backbone.output_shape()
    assert sorted(shape) == ["res4"]
    assert shape["res4"].channels == 32
    assert shape["res4"].stride == 16


def test_full_width_r50_channels():
    cfg = get_cfg()
    cfg.MODEL.TRIDENT = CfgNode()
    cfg.MODEL.TRIDENT.NUM_BRANCH = 3
    cfg.MODEL.TRIDENT.BRANCH_DILATIONS = [1, 2, 3]
    cfg.MODEL.TRIDENT.TRIDENT_STAGE = "res4"
    cfg.MODEL.TRIDENT.TEST_BRANCH_IDX = 1
    backbone = build(cfg)
    shape = backbone.output_shape()
    assert shape["res4"].channels == 1024
    assert shape["res4"].stride == 16
    res4 = stage_blocks(backbone, "res4")
    assert len(res4) == 6
    assert tuple(res4[0].state_dict()["conv1.weight"].shape) == (256, 512, 1, 1)
    assert tuple(res4[0].state_dict()["conv2.weight"].shape) == (256, 256, 3, 3)
    assert tuple(res4[0].state_dict()["shortcut.weight"].shape) == (1024, 512, 1, 1)
    # default STRIDE_IN_1X1 puts the stride of the first trident block in its 1x1 conv
    assert res4[0].conv1.stride == (2, 2)
    assert res4[1].conv1.stride == (1, 1)


@pytest.mark.parametrize("depth,blocks", [(50, [3, 4, 6]), (101, [3, 4, 23]), (152, [3, 8, 36])])
def test_depth_selects_the_number_of_blocks(depth, blocks):
    backbone = build(make_cfg(DEPTH=depth))
    assert [len(stage_blocks(backbone, n)) for n in ("res2", "res3", "res4")] == blocks
    res4 = stage_blocks(backbone, "res4")
    assert [b.concat_output for b in res4] == [False] * (blocks[2] - 1) + [True]


def test_unsupported_depth_is_a_key_error():
    with pytest.raises(KeyError):
        build(make_cfg(DEPTH=18))


def test_training_forward_multiplies_the_batch_by_the_branches():
    backbone = build(make_cfg())
    assert backbone.training
    out = backbone(images(2))
    assert sorted(out) == ["res4"]
    assert out["res4"].shape == (6, 32, 4, 4)


def test_eval_fast_branch_matches_plain_resnet_with_that_dilation_free_branch():
    # branch 0 has dilation 1, so trident-fast inference on it is an ordinary ResNet
    cfg = make_cfg(test_branch_idx=0)
    trident = build(cfg)
    state = refill(trident, seed=1)
    plain = build_resnet_backbone(cfg, ShapeSpec(channels=3))
    plain.load_state_dict(state)
    trident.eval()
    plain.eval()
    x = images(2, seed=2)
    out = trident(x)["res4"]
    assert out.shape == (2, 32, 4, 4)
    want = plain(x)["res4"]
    assert float(want.abs().max()) > 0
    assert torch.allclose(out, want, rtol=1e-4, atol=1e-5)


def test_eval_fast_middle_branch_differs_from_the_plain_branch():
    cfg = make_cfg(test_branch_idx=1)
    trident = build(cfg)
    state = refill(trident, seed=1)
    plain = build_resnet_backbone(cfg, ShapeSpec(channels=3))
    plain.load_state_dict(state)
    trident.eval()
    plain.eval()
    x = images(2, seed=2)
    out = trident(x)["res4"]
    assert out.shape == (2, 32, 4, 4)
    assert not torch.allclose(out, plain(x)["res4"], rtol=1e-3, atol=1e-4)


def test_eval_with_all_branches_concatenates_branch_after_branch():
    x = images(2, seed=3)
    full = build(make_cfg(test_branch_idx=-1))
    state = refill(full, seed=4)
    full.eval()
    out = full(x)["res4"]
    assert out.shape == (6, 32, 4, 4)
    for idx in range(3):
        single = build(make_cfg(test_branch_idx=idx))
        single.load_state_dict(state)
        single.eval()
        want = single(x)["res4"]
        assert want.shape == (2, 32, 4, 4)
        assert torch.allclose(out[2 * idx : 2 * idx + 2], want, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(out[0:2], out[2:4], rtol=1e-3, atol=1e-4)


def test_same_weights_serve_any_number_of_branches():
    # the branches share their parameters, so the state of a 3-branch model fits a 2-branch one
    three = build(make_cfg())
    two = build(make_cfg(num_branch=2, dilations=(1, 2)))
    assert sorted(three.state_dict()) == sorted(two.state_dict())
    two.load_state_dict(three.state_dict())
    out = two(images(1))["res4"]
    assert out.shape == (2, 32, 4, 4)


def test_trident_stage_res3_and_later_outputs():
    cfg = make_cfg(stage="res3")
    cfg.MODEL.RESNETS.OUT_FEATURES = ["res3", "res5"]
    backbone = build(cfg)
    assert all(isinstance(b, TridentBottleneckBlock) for b in stage_blocks(backbone, "res3"))
    assert [b.concat_output for b in stage_blocks(backbone, "res3")] == [False, False, False, True]
    for name in ("res2", "res4", "res5"):
        assert not any(isinstance(b, TridentBottleneckBlock) for b in stage_blocks(backbone, name))
    shape = backbone.output_shape()
    assert sorted(shape) == ["res3", "res5"]
    assert (shape["res3"].channels, shape["res3"].stride) == (16, 8)
    assert (shape["res5"].channels, shape["res5"].stride) == (64, 32)
    out = backbone(images(1))
    assert out["res3"].shape == (3, 16, 8, 8)
    assert out["res5"].shape == (3, 64, 2, 2)


def test_stages_stop_at_the_last_output_feature():
    cfg = make_cfg(stage="res4")
    cfg.MODEL.RESNETS.OUT_FEATURES = ["res2"]
    backbone = build(cfg)
    assert sorted(name for name, _ in backbone.named_children()) == ["res2", "stem"]
    assert not any(isinstance(m, TridentBottleneckBlock) for m in backbone.modules())
    assert backbone(images(1))["res2"].shape == (1, 8, 16, 16)


def test_res5_dilation_two_keeps_the_stride_of_res5():
    cfg = make_cfg(RES5_DILATION=2)
    cfg.MODEL.RESNETS.OUT_FEATURES = ["res5"]
    backbone = build(cfg)
    shape = backbone.output_shape()["res5"]
    assert (shape.channels, shape.stride) == (64, 16)
    assert [b.stride for b in stage_blocks(backbone, "res5")] == [1, 1, 1]


def test_res5_dilation_other_than_one_or_two_is_refused():
    with pytest.raises(AssertionError, match="res5_dilation cannot be 3."):
        build(make_cfg(RES5_DILATION=3))


def test_deformable_conv_in_the_trident_stage_is_refused():
    cfg = make_cfg(DEFORM_ON_PER_STAGE=[False, False, True, False])
    with pytest.raises(AssertionError, match="Not support deformable conv in Trident blocks yet."):
        build(cfg)


def test_deformable_conv_in_another_stage_is_built():
    cfg = make_cfg(DEFORM_ON_PER_STAGE=[False, True, False, False])
    backbone = build(cfg)
    assert all(isinstance(b, DeformBottleneckBlock) for b in stage_blocks(backbone, "res3"))
    assert all(isinstance(b, TridentBottleneckBlock) for b in stage_blocks(backbone, "res4"))


def test_branch_count_must_match_the_dilations():
    with pytest.raises(AssertionError):
        build(make_cfg(num_branch=2, dilations=(1, 2, 3)))


def test_unknown_trident_stage_is_a_key_error():
    with pytest.raises(KeyError):
        build(make_cfg(stage="res6"))


def trainable(backbone):
    return sorted({name.split(".")[0] for name, p in backbone.named_parameters() if p.requires_grad})


def test_default_freeze_at_two_freezes_stem_and_res2():
    backbone = build(make_cfg(NORM="BN"))
    assert trainable(backbone) == ["res3", "res4"]
    assert isinstance(backbone.stem.conv1.norm, FrozenBatchNorm2d)
    assert isinstance(stage_blocks(backbone, "res2")[0].conv1.norm, FrozenBatchNorm2d)
    res4_norm = stage_blocks(backbone, "res4")[0].conv2.norm
    assert isinstance(res4_norm, torch.nn.BatchNorm2d)
    assert not isinstance(res4_norm, FrozenBatchNorm2d)


def test_freeze_at_zero_freezes_nothing_and_four_freezes_the_trident_stage():
    cfg = make_cfg(NORM="BN")
    cfg.MODEL.BACKBONE.FREEZE_AT = 0
    backbone = build(cfg)
    assert trainable(backbone) == ["res2", "res3", "res4", "stem"]
    assert not isinstance(backbone.stem.conv1.norm, FrozenBatchNorm2d)

    cfg = make_cfg(NORM="BN")
    cfg.MODEL.BACKBONE.FREEZE_AT = 4
    backbone = build(cfg)
    assert trainable(backbone) == []
    res4 = stage_blocks(backbone, "res4")
    assert all(isinstance(b, TridentBottleneckBlock) for b in res4)
    assert isinstance(res4[0].conv2.norm, FrozenBatchNorm2d)
    assert isinstance(res4[0].shortcut.norm, FrozenBatchNorm2d)

    cfg = make_cfg()
    cfg.MODEL.BACKBONE.FREEZE_AT = 1
    assert trainable(build(cfg)) == ["res2", "res3", "res4"]


def test_norm_and_groups_come_from_the_config():
    cfg = make_cfg(NORM="BN", NUM_GROUPS=2, STRIDE_IN_1X1=False)
    backbone = build(cfg)
    res4 = stage_blocks(backbone, "res4")
    assert isinstance(res4[0].conv2.norm, torch.nn.BatchNorm2d)
    assert not isinstance(res4[0].conv2.norm, FrozenBatchNorm2d)
    # bottleneck width is NUM_GROUPS * WIDTH_PER_GROUP, doubled per stage; conv2 is grouped
    assert tuple(res4[0].state_dict()["conv2.weight"].shape) == (16, 8, 3, 3)
    assert res4[0].conv1.stride == (1, 1)
    assert backbone(images(1))["res4"].shape == (3, 32, 4, 4)


def test_input_channels_come_from_the_input_shape():
    backbone = build(make_cfg(), channels=1)
    assert tuple(backbone.stem.conv1.weight.shape) == (4, 1, 7, 7)
    out = backbone(torch.zeros(1, 1, 32, 32))
    assert out["res4"].shape == (3, 32, 2, 2)


def test_registered_as_a_backbone_and_built_by_name():
    assert "build_trident_resnet_backbone" in BACKBONE_REGISTRY
    cfg = make_cfg(test_branch_idx=-1)
    cfg.MODEL.BACKBONE.NAME = "build_trident_resnet_backbone"
    backbone = build_backbone(cfg)
    assert isinstance(backbone, ResNet)
    assert all(isinstance(b, TridentBottleneckBlock) for b in stage_blocks(backbone, "res4"))
    backbone.eval()
    assert backbone(images(1))["res4"].shape == (3, 32, 4, 4)
