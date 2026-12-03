# Inputs and configurations of the DensePose HRNet backbone that the tests leave open.
import pathlib
import sys

import torch

try:
    import detectron2  # noqa: F401
except ImportError:  # run from another directory than the repository's
    for parent in pathlib.Path(__file__).resolve().parents:
        if (parent / "detectron2" / "__init__.py").is_file():
            sys.path.insert(0, str(parent))
            break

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


def tiny_cfg(block="BASIC", stage4_branches=4):
    cfg = get_cfg()
    add_densepose_config(cfg)
    hrnet = cfg.MODEL.HRNET
    for stage, branches in ((hrnet.STAGE2, 2), (hrnet.STAGE3, 3), (hrnet.STAGE4, stage4_branches)):
        stage.NUM_MODULES = 1
        stage.NUM_BRANCHES = branches
        stage.BLOCK = block
        stage.NUM_BLOCKS = [1] * branches
        stage.NUM_CHANNELS = [2 * 2**i for i in range(branches)]
    return cfg


def layout(model, height, width, batch=1):
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(batch, 3, height, width))
    spec = model.output_shape()
    return {
        "declared": [[name, spec[name].channels, spec[name].stride] for name in spec],
        "produced": [[name, list(value.shape)] for name, value in out.items()],
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def scenario_bottleneck_blocks_in_every_stage():
    return layout(PoseHigherResolutionNet(tiny_cfg(block="BOTTLENECK")), 32, 48)


def scenario_stage2_with_three_branches():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE2.NUM_BRANCHES = 3
    cfg.MODEL.HRNET.STAGE2.NUM_BLOCKS = [1, 1, 1]
    cfg.MODEL.HRNET.STAGE2.NUM_CHANNELS = [2, 4, 8]
    return layout(PoseHigherResolutionNet(cfg), 16, 16)


def scenario_stage2_with_one_branch():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE2.NUM_BRANCHES = 1
    cfg.MODEL.HRNET.STAGE2.NUM_BLOCKS = [1]
    cfg.MODEL.HRNET.STAGE2.NUM_CHANNELS = [2]
    return layout(PoseHigherResolutionNet(cfg), 16, 16)


def scenario_stage3_with_zero_modules():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE3.NUM_MODULES = 0
    return layout(PoseHigherResolutionNet(cfg), 16, 16)


def scenario_stage4_with_five_branches_wide_image():
    return layout(PoseHigherResolutionNet(tiny_cfg(stage4_branches=5)), 8, 80, batch=2)


def scenario_default_config_single_pixel_image():
    cfg = get_cfg()
    add_densepose_config(cfg)
    return layout(build_pose_hrnet_backbone(cfg, ShapeSpec(channels=3)), 1, 1)


def scenario_unknown_block_name():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE2.BLOCK = "RESIDUAL"
    return PoseHigherResolutionNet(cfg)


def scenario_lowercase_block_name():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE4.BLOCK = "basic"
    return PoseHigherResolutionNet(cfg)


def scenario_stage2_blocks_list_too_short():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE2.NUM_BLOCKS = [1]
    return PoseHigherResolutionNet(cfg)


def scenario_stage4_blocks_list_too_long():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE4.NUM_BLOCKS = [1, 1, 1, 1, 1]
    return PoseHigherResolutionNet(cfg)


def scenario_stage3_channels_list_too_short():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE3.NUM_CHANNELS = [2, 4]
    return PoseHigherResolutionNet(cfg)


def scenario_stage4_blocks_and_channels_lists_both_wrong():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE4.NUM_BLOCKS = [1, 1]
    cfg.MODEL.HRNET.STAGE4.NUM_CHANNELS = [2, 4, 8]
    return build_pose_hrnet_backbone(cfg, ShapeSpec(channels=3))


def scenario_config_without_hrnet_section():
    return PoseHigherResolutionNet(get_cfg())


def scenario_stem_inplanes_32_builds_and_reports_outputs():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STEM_INPLANES = 32
    model = PoseHigherResolutionNet(cfg)
    spec = model.output_shape()
    return [[name, spec[name].channels, spec[name].stride] for name in spec]


def scenario_zero_blocks_in_a_branch():
    cfg = tiny_cfg()
    cfg.MODEL.HRNET.STAGE2.NUM_BLOCKS = [0, 0]
    return layout(PoseHigherResolutionNet(cfg), 16, 16)
