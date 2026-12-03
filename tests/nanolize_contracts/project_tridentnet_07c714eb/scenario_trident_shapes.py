"""Shapes and refusals of the trident block, stage and backbone for single inputs."""
import sys
from pathlib import Path

import torch


def project_dir():
    for base in list(Path(__file__).resolve().parents) + [Path.cwd()]:
        candidate = base / "projects" / "TridentNet"
        if (candidate / "train_net.py").is_file():
            return candidate
    raise RuntimeError("projects/TridentNet not found")


if str(project_dir()) not in sys.path:
    sys.path.insert(0, str(project_dir()))

from detectron2.config import CfgNode, get_cfg  # noqa: E402
from detectron2.layers import ShapeSpec  # noqa: E402
from tridentnet.trident_backbone import (  # noqa: E402
    TridentBottleneckBlock,
    build_trident_resnet_backbone,
    make_trident_stage,
)


def shapes(out):
    if isinstance(out, list):
        return [list(o.shape) for o in out]
    return list(out.shape)


def ones_block(**kwargs):
    block = TridentBottleneckBlock(1, 1, bottleneck_channels=1, norm="", **kwargs)
    block.load_state_dict({k: torch.ones_like(v) for k, v in block.state_dict().items()})
    return block


def small_cfg(**trident):
    cfg = get_cfg()
    cfg.MODEL.TRIDENT = CfgNode()
    cfg.MODEL.TRIDENT.NUM_BRANCH = trident.get("num_branch", 3)
    cfg.MODEL.TRIDENT.BRANCH_DILATIONS = trident.get("dilations", [1, 2, 3])
    cfg.MODEL.TRIDENT.TRIDENT_STAGE = trident.get("stage", "res4")
    cfg.MODEL.TRIDENT.TEST_BRANCH_IDX = trident.get("test_branch_idx", 1)
    cfg.MODEL.RESNETS.STEM_OUT_CHANNELS = 4
    cfg.MODEL.RESNETS.WIDTH_PER_GROUP = 2
    cfg.MODEL.RESNETS.RES2_OUT_CHANNELS = 8
    return cfg


def scenario_block_default_branches_odd_size_stride_two():
    block = TridentBottleneckBlock(2, 6, bottleneck_channels=2, stride=2)
    return shapes(block(torch.zeros(2, 2, 7, 5)))


def scenario_block_four_branches_concat():
    block = TridentBottleneckBlock(
        2, 2, bottleneck_channels=2, num_branch=4, dilations=(1, 2, 3, 4), concat_output=True
    )
    return shapes(block(torch.zeros(1, 2, 6, 6)))


def scenario_block_one_pixel_input():
    block = TridentBottleneckBlock(2, 4, bottleneck_channels=2, norm="")
    return shapes(block(torch.zeros(1, 2, 1, 1)))


def scenario_block_all_ones_weights_three_dilations_on_3x3_ones():
    out = ones_block()(torch.ones(1, 1, 3, 3))
    return [o.tolist() for o in out]


def scenario_block_all_ones_weights_eval_last_branch():
    block = ones_block(test_branch_idx=2).eval()
    return [o.tolist() for o in block(torch.ones(1, 1, 5, 5))]


def scenario_block_dilations_longer_than_num_branch():
    return TridentBottleneckBlock(2, 4, bottleneck_channels=2, num_branch=1, dilations=(1, 2))


def scenario_stage_two_blocks_attributes():
    blocks = make_trident_stage(
        TridentBottleneckBlock, 2, in_channels=2, out_channels=4, bottleneck_channels=2
    )
    return [
        [type(b).__name__, b.in_channels, b.out_channels, b.stride, b.num_branch, b.concat_output]
        for b in blocks
    ]


def scenario_stage_zero_blocks():
    return make_trident_stage(
        TridentBottleneckBlock, 0, in_channels=2, out_channels=4, bottleneck_channels=2
    )


def scenario_stage_concat_output_per_block_given_too():
    return make_trident_stage(
        TridentBottleneckBlock,
        2,
        in_channels=2,
        out_channels=4,
        bottleneck_channels=2,
        concat_output=False,
    )


def scenario_backbone_res5_dilation_four():
    cfg = small_cfg()
    cfg.MODEL.RESNETS.RES5_DILATION = 4
    return build_trident_resnet_backbone(cfg, ShapeSpec(channels=3))


def scenario_backbone_deform_on_trident_stage():
    cfg = small_cfg(stage="res3")
    cfg.MODEL.RESNETS.DEFORM_ON_PER_STAGE = [False, True, False, False]
    return build_trident_resnet_backbone(cfg, ShapeSpec(channels=3))


def scenario_backbone_res5_trident_two_branches_eval_all():
    cfg = small_cfg(stage="res5", num_branch=2, dilations=[1, 3], test_branch_idx=-1)
    cfg.MODEL.RESNETS.OUT_FEATURES = ["res4", "res5"]
    backbone = build_trident_resnet_backbone(cfg, ShapeSpec(channels=3)).eval()
    out = backbone(torch.zeros(1, 3, 64, 64))
    spec = backbone.output_shape()
    return [
        sorted((k, list(v.shape)) for k, v in out.items()),
        sorted((k, v.channels, v.stride) for k, v in spec.items()),
        [type(m).__name__ for m in backbone.res5.children()],
    ]


def scenario_backbone_parameter_names_of_trident_stage_first_block():
    backbone = build_trident_resnet_backbone(small_cfg(), ShapeSpec(channels=3))
    return sorted(
        (k, list(v.shape)) for k, v in backbone.state_dict().items() if k.startswith("res4.0.")
    )
