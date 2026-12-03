# Copyright (c) Facebook, Inc. and its affiliates.
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.utils.registry import Registry

from .backbone import Backbone

BACKBONE_REGISTRY = Registry("BACKBONE")
BACKBONE_REGISTRY.__doc__ = """
Registry of backbones: a registered callable takes a :class:`detectron2.config.CfgNode` and
the :class:`detectron2.layers.ShapeSpec` of the input, and returns a :class:`Backbone`.
"""


def build_backbone(cfg, input_shape=None):
    if input_shape is None:
        input_shape = ShapeSpec(channels=len(cfg.MODEL.PIXEL_MEAN))
    backbone = BACKBONE_REGISTRY.get(cfg.MODEL.BACKBONE.NAME)(cfg, input_shape)
    assert isinstance(backbone, Backbone)
    return backbone
