# Copyright (c) Facebook, Inc. and its affiliates.
from abc import ABCMeta, abstractmethod
from typing import Dict
import torch.nn as nn

from detectron2.layers.shape_spec import ShapeSpec

__all__ = ["Backbone"]


class Backbone(nn.Module, metaclass=ABCMeta):
    """Subclasses return a dict of named feature maps from forward and describe them in
    _out_features (names), _out_feature_channels and _out_feature_strides (by name)."""

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self):
        pass

    @property
    def size_divisibility(self) -> int:
        """Input height and width must be multiples of this; 0 for no such need."""
        return 0

    @property
    def padding_constraints(self) -> Dict[str, int]:
        """Further needs for input padding, e.g. {"square_size": n} for square inputs of side n."""
        return {}

    def output_shape(self):
        return {
            name: ShapeSpec(
                channels=self._out_feature_channels[name], stride=self._out_feature_strides[name]
            )
            for name in self._out_features
        }
