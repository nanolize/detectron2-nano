# Copyright (c) Facebook, Inc. and its affiliates.
from .chart import DensePoseChartLoss, DensePoseChartWithConfidenceLoss
from .cse import DensePoseCseLoss
from .utils import DENSEPOSE_LOSS_REGISTRY

__all__ = [
    "DensePoseChartLoss",
    "DensePoseChartWithConfidenceLoss",
    "DensePoseCseLoss",
    "DENSEPOSE_LOSS_REGISTRY",
]
