# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Optional
from torch import nn

from detectron2.config.config import CfgNode

from .cse.embedder import Embedder
from .filter import DensePoseDataFilter

# The registries are imported inside the builders: their modules import this package.


def build_densepose_predictor(cfg: CfgNode, input_channels: int):
    from .predictors import DENSEPOSE_PREDICTOR_REGISTRY

    name = cfg.MODEL.ROI_DENSEPOSE_HEAD.PREDICTOR_NAME
    return DENSEPOSE_PREDICTOR_REGISTRY.get(name)(cfg, input_channels)


def build_densepose_data_filter(cfg: CfgNode):
    return DensePoseDataFilter(cfg)


def build_densepose_head(cfg: CfgNode, input_channels: int):
    from .roi_heads.heads import ROI_DENSEPOSE_HEAD_REGISTRY

    name = cfg.MODEL.ROI_DENSEPOSE_HEAD.NAME
    return ROI_DENSEPOSE_HEAD_REGISTRY.get(name)(cfg, input_channels)


def build_densepose_losses(cfg: CfgNode):
    from .losses import DENSEPOSE_LOSS_REGISTRY

    return DENSEPOSE_LOSS_REGISTRY.get(cfg.MODEL.ROI_DENSEPOSE_HEAD.LOSS_NAME)(cfg)


def build_densepose_embedder(cfg: CfgNode) -> Optional[nn.Module]:
    """Embedder of mesh vertices, one sub-embedder per mesh; None if the config has none."""
    if cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE.EMBEDDERS:
        return Embedder(cfg)
    return None
