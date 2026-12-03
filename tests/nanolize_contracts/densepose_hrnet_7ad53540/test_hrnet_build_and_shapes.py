# Construction, configuration and output layout of the DensePose HRNet backbone.
import pathlib
import re
import sys

import pytest
import torch

try:
    import densepose  # noqa: F401
except ImportError:  # the DensePose project lives beside the main package in the repository
    for parent in pathlib.Path(__file__).resolve().parents:
        if (parent / "projects" / "DensePose" / "densepose").is_dir():
            sys.path.insert(0, str(parent / "projects" / "DensePose"))
            break

from densepose import add_densepose_config
from densepose.modeling.hrnet import PoseHigherResolutionNet, build_pose_hrnet_backbone
from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec
from detectron2.modeling import BACKBONE_REGISTRY, Backbone, build_backbone


def default_cfg():
    cfg = get_cfg()
    add_densepose_config(cfg)
    return cfg


def tiny_cfg(stage4_branches=4, modules=1, blocks=1):
    """An HRNet with 2/4/8/... channels, so that a test builds and runs it quickly."""
    cfg = default_cfg()
    hrnet = cfg.MODEL.HRNET
    for stage, branches in ((hrnet.STAGE2, 2), (hrnet.STAGE3, 3), (hrnet.STAGE4, stage4_branches)):
        stage.NUM_MODULES = modules
        stage.NUM_BRANCHES = branches
        stage.BLOCK = "BASIC"
        stage.NUM_BLOCKS = [blocks] * branches
        stage.NUM_CHANNELS = [2 * 2**i for i in range(branches)]
    return cfg


def shapes(out):
    return {name: tuple(value.shape) for name, value in out.items()}


def test_default_config_builds_w32_backbone():
    model = build_pose_hrnet_backbone(default_cfg(), ShapeSpec(channels=3))
    assert isinstance(model, PoseHigherResolutionNet)
    assert isinstance(model, Backbone)
    assert isinstance(model, torch.nn.Module)
    assert model.output_shape() == {
        "p1": ShapeSpec(channels=32, stride=1),
        "p2": ShapeSpec(channels=64, stride=1),
        "p3": ShapeSpec(channels=128, stride=1),
        "p4": ShapeSpec(channels=256, stride=1),
    }
    assert list(model.output_shape().keys()) == ["p1", "p2", "p3", "p4"]
    assert model.size_divisibility == 0
    assert model.padding_constraints == {}
    assert sum(p.numel() for p in model.parameters()) == 29305536

    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 64, 64))
    assert isinstance(out, dict)
    assert list(out.keys()) == ["p1", "p2", "p3", "p4"]
    assert shapes(out) == {
        "p1": (1, 32, 16, 16),
        "p2": (1, 64, 8, 8),
        "p3": (1, 128, 4, 4),
        "p4": (1, 256, 2, 2),
    }
    assert all(value.dtype == torch.float32 for value in out.values())


def test_class_constructor_takes_cfg_and_ignores_extra_keywords():
    cfg = tiny_cfg()
    plain = PoseHigherResolutionNet(cfg)
    extra = PoseHigherResolutionNet(cfg, input_shape=ShapeSpec(channels=3), anything=1)
    expected = {
        "p1": ShapeSpec(channels=2, stride=1),
        "p2": ShapeSpec(channels=4, stride=1),
        "p3": ShapeSpec(channels=8, stride=1),
        "p4": ShapeSpec(channels=16, stride=1),
    }
    assert isinstance(plain, Backbone)
    assert plain.output_shape() == expected
    assert extra.output_shape() == expected
    assert sum(p.numel() for p in plain.parameters()) == 352572
    assert sum(p.numel() for p in extra.parameters()) == 352572


def test_builder_does_not_depend_on_input_shape():
    cfg = tiny_cfg()
    for input_shape in (ShapeSpec(channels=3), ShapeSpec(channels=7, height=5, width=5), None):
        model = build_pose_hrnet_backbone(cfg, input_shape)
        assert isinstance(model, PoseHigherResolutionNet)
        assert {k: v.channels for k, v in model.output_shape().items()} == {"p1": 2, "p2": 4, "p3": 8, "p4": 16}
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 8, 8))
        assert shapes(out) == {"p1": (1, 2, 2, 2), "p2": (1, 4, 1, 1), "p3": (1, 8, 1, 1), "p4": (1, 16, 1, 1)}


def test_backbone_is_registered_under_its_function_name():
    cfg = tiny_cfg()
    assert "build_pose_hrnet_backbone" in BACKBONE_REGISTRY
    registered = BACKBONE_REGISTRY.get("build_pose_hrnet_backbone")
    model = registered(cfg, ShapeSpec(channels=3))
    assert isinstance(model, PoseHigherResolutionNet)
    assert list(model.output_shape().keys()) == ["p1", "p2", "p3", "p4"]

    cfg.MODEL.BACKBONE.NAME = "build_pose_hrnet_backbone"
    built = build_backbone(cfg)
    assert isinstance(built, PoseHigherResolutionNet)
    assert built.output_shape() == model.output_shape()


@pytest.mark.parametrize(
    "size, expected",
    [
        ((1, 1), [(1, 1), (1, 1), (1, 1), (1, 1)]),
        ((4, 4), [(1, 1), (1, 1), (1, 1), (1, 1)]),
        ((5, 5), [(2, 2), (1, 1), (1, 1), (1, 1)]),
        ((3, 5), [(1, 2), (1, 1), (1, 1), (1, 1)]),
        ((17, 31), [(5, 8), (3, 4), (2, 2), (1, 1)]),
        ((33, 47), [(9, 12), (5, 6), (3, 3), (2, 2)]),
        ((64, 64), [(16, 16), (8, 8), (4, 4), (2, 2)]),
    ],
)
def test_output_resolutions_halve_from_a_quarter_of_the_input(size, expected):
    model = PoseHigherResolutionNet(tiny_cfg()).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, size[0], size[1]))
    assert list(out.keys()) == ["p1", "p2", "p3", "p4"]
    channels = [2, 4, 8, 16]
    assert [tuple(v.shape) for v in out.values()] == [(2, c) + hw for c, hw in zip(channels, expected)]


def test_empty_batch_in_eval_mode_gives_empty_maps():
    model = PoseHigherResolutionNet(tiny_cfg()).eval()
    with torch.no_grad():
        out = model(torch.zeros(0, 3, 8, 8))
    assert shapes(out) == {"p1": (0, 2, 2, 2), "p2": (0, 4, 1, 1), "p3": (0, 8, 1, 1), "p4": (0, 16, 1, 1)}


@pytest.mark.parametrize(
    "branches, names, last_shapes",
    [
        (3, ["p1", "p2", "p3"], [(1, 2, 8, 12), (1, 4, 4, 6), (1, 8, 2, 3)]),
        (4, ["p1", "p2", "p3", "p4"], [(1, 2, 8, 12), (1, 4, 4, 6), (1, 8, 2, 3), (1, 16, 1, 2)]),
        (
            5,
            ["p1", "p2", "p3", "p4", "p5"],
            [(1, 2, 8, 12), (1, 4, 4, 6), (1, 8, 2, 3), (1, 16, 1, 2), (1, 32, 1, 1)],
        ),
    ],
)
def test_stage4_branches_decide_the_output_features(branches, names, last_shapes):
    model = PoseHigherResolutionNet(tiny_cfg(stage4_branches=branches)).eval()
    spec = model.output_shape()
    assert list(spec.keys()) == names
    assert [spec[name].channels for name in names] == [2 * 2**i for i in range(branches)]
    assert [spec[name].stride for name in names] == [1] * branches
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 32, 48))
    assert list(out.keys()) == names
    assert [tuple(out[name].shape) for name in names] == last_shapes


@pytest.mark.parametrize(
    "modules, blocks, parameters",
    [(1, 1, 352572), (2, 2, 381148)],
)
def test_modules_and_blocks_add_layers_without_changing_the_outputs_layout(modules, blocks, parameters):
    model = PoseHigherResolutionNet(tiny_cfg(modules=modules, blocks=blocks)).eval()
    assert sum(p.numel() for p in model.parameters()) == parameters
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 32, 48))
    assert shapes(out) == {"p1": (1, 2, 8, 12), "p2": (1, 4, 4, 6), "p3": (1, 8, 2, 3), "p4": (1, 16, 1, 2)}


def test_number_of_blocks_must_match_number_of_branches():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE2.NUM_BLOCKS = [1]
    with pytest.raises(ValueError, match=re.escape("NUM_BRANCHES(2) <> NUM_BLOCKS(1)")):
        PoseHigherResolutionNet(cfg)
    with pytest.raises(ValueError, match=re.escape("NUM_BRANCHES(2) <> NUM_BLOCKS(1)")):
        build_pose_hrnet_backbone(cfg, ShapeSpec(channels=3))


def test_number_of_channels_must_match_number_of_branches():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE3.NUM_CHANNELS = [2, 4]
    with pytest.raises(ValueError, match=re.escape("NUM_BRANCHES(3) <> NUM_CHANNELS(2)")):
        PoseHigherResolutionNet(cfg)

    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE4.NUM_CHANNELS = [2, 4, 8, 16, 32]
    with pytest.raises(ValueError, match=re.escape("NUM_BRANCHES(4) <> NUM_CHANNELS(5)")):
        PoseHigherResolutionNet(cfg)

    # the same configuration with matching lists is accepted
    cfg.MODEL.HRNET.STAGE4.NUM_CHANNELS = [2, 4, 8, 16]
    assert list(PoseHigherResolutionNet(cfg).output_shape().keys()) == ["p1", "p2", "p3", "p4"]


def test_config_without_hrnet_section_is_rejected():
    with pytest.raises(AttributeError):
        PoseHigherResolutionNet(get_cfg())
    with pytest.raises(AttributeError):
        build_pose_hrnet_backbone(get_cfg(), ShapeSpec(channels=3))


def test_forward_rejects_input_without_three_channels():
    model = PoseHigherResolutionNet(tiny_cfg()).eval()
    with torch.no_grad():
        with pytest.raises(RuntimeError):
            model(torch.zeros(1, 1, 8, 8))
        # the network still works afterwards
        out = model(torch.zeros(1, 3, 8, 8))
    assert shapes(out) == {"p1": (1, 2, 2, 2), "p2": (1, 4, 1, 1), "p3": (1, 8, 1, 1), "p4": (1, 16, 1, 1)}
