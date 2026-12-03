# Copyright (c) Facebook, Inc. and its affiliates.
from dataclasses import dataclass
from enum import Enum

from detectron2.config.config import CfgNode


class DensePoseUVConfidenceType(Enum):
    """
    Statistical model of the UV residuals (Neverova et al., "Correlated Uncertainty for
    Learning Dense Correspondences from Noisy Labels", NeurIPS 2019): independent identically
    distributed with isotropic covariance, or independent with anisotropic covariances.
    """

    IID_ISO = "iid_iso"
    INDEP_ANISO = "indep_aniso"


@dataclass
class DensePoseUVConfidenceConfig:
    enabled: bool = False
    # lower bound on UV confidences
    epsilon: float = 0.01
    type: DensePoseUVConfidenceType = DensePoseUVConfidenceType.IID_ISO


@dataclass
class DensePoseSegmConfidenceConfig:
    enabled: bool = False
    # lower bound on confidence values
    epsilon: float = 0.01


@dataclass
class DensePoseConfidenceModelConfig:
    uv_confidence: DensePoseUVConfidenceConfig
    segm_confidence: DensePoseSegmConfidenceConfig

    @staticmethod
    def from_cfg(cfg: CfgNode) -> "DensePoseConfidenceModelConfig":
        head = cfg.MODEL.ROI_DENSEPOSE_HEAD
        return DensePoseConfidenceModelConfig(
            uv_confidence=DensePoseUVConfidenceConfig(
                enabled=head.UV_CONFIDENCE.ENABLED,
                epsilon=head.UV_CONFIDENCE.EPSILON,
                type=DensePoseUVConfidenceType(head.UV_CONFIDENCE.TYPE),
            ),
            segm_confidence=DensePoseSegmConfidenceConfig(
                enabled=head.SEGM_CONFIDENCE.ENABLED,
                epsilon=head.SEGM_CONFIDENCE.EPSILON,
            ),
        )
