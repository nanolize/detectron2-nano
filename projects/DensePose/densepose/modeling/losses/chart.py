# Copyright (c) Facebook, Inc. and its affiliates.
import math
from typing import Any, List
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config.config import CfgNode
from detectron2.structures.instances import Instances

from ..confidence import DensePoseConfidenceModelConfig, DensePoseUVConfidenceType
from .segm import MaskOrSegmentationLoss
from .utils import (
    DENSEPOSE_LOSS_REGISTRY,
    BilinearInterpolationHelper,
    ChartBasedAnnotationsAccumulator,
    LossDict,
    extract_packed_annotations_from_matches,
)


@DENSEPOSE_LOSS_REGISTRY.register()
class DensePoseChartLoss:
    """
    For outputs u, v, fine_segm [N, C, S, S] and coarse_segm [N, D, S, S]:
    smooth L1 of U and V and cross entropy of I at the annotated points, cross
    entropy of S. The fake losses are zeros that depend on the outputs, for
    batches without ground truth.
    """

    def __init__(self, cfg: CfgNode):
        head_cfg = cfg.MODEL.ROI_DENSEPOSE_HEAD
        self.heatmap_size = head_cfg.HEATMAP_SIZE
        self.w_points = head_cfg.POINT_REGRESSION_WEIGHTS
        self.w_part = head_cfg.PART_WEIGHTS
        self.w_segm = head_cfg.INDEX_WEIGHTS
        self.n_segm_chan = head_cfg.NUM_COARSE_SEGM_CHANNELS
        self.segm_trained_by_masks = head_cfg.COARSE_SEGM_TRAINED_BY_MASKS
        self.segm_loss = MaskOrSegmentationLoss(cfg)

    def __call__(
        self, proposals_with_gt: List[Instances], densepose_predictor_outputs: Any, **kwargs
    ) -> LossDict:
        if not len(proposals_with_gt):
            return self.produce_fake_densepose_losses(densepose_predictor_outputs)

        packed_annotations = extract_packed_annotations_from_matches(
            proposals_with_gt, ChartBasedAnnotationsAccumulator()
        )
        if packed_annotations is None:
            return self.produce_fake_densepose_losses(densepose_predictor_outputs)

        h, w = densepose_predictor_outputs.u.shape[2:]
        interpolator = BilinearInterpolationHelper.from_matches(packed_annotations, (h, w))

        j_valid_fg = interpolator.j_valid * (packed_annotations.fine_segm_labels_gt > 0)
        if not torch.any(j_valid_fg):
            return self.produce_fake_densepose_losses(densepose_predictor_outputs)

        args = (
            proposals_with_gt,
            densepose_predictor_outputs,
            packed_annotations,
            interpolator,
            j_valid_fg,
        )
        losses_uv = self.produce_densepose_losses_uv(*args)
        losses_segm = self.produce_densepose_losses_segm(*args)
        return {**losses_uv, **losses_segm}

    def produce_fake_densepose_losses(self, densepose_predictor_outputs: Any) -> LossDict:
        return {
            **self.produce_fake_densepose_losses_uv(densepose_predictor_outputs),
            **self.produce_fake_densepose_losses_segm(densepose_predictor_outputs),
        }

    def produce_fake_densepose_losses_uv(self, densepose_predictor_outputs: Any) -> LossDict:
        return {
            "loss_densepose_U": densepose_predictor_outputs.u.sum() * 0,
            "loss_densepose_V": densepose_predictor_outputs.v.sum() * 0,
        }

    def produce_fake_densepose_losses_segm(self, densepose_predictor_outputs: Any) -> LossDict:
        return {
            "loss_densepose_I": densepose_predictor_outputs.fine_segm.sum() * 0,
            "loss_densepose_S": self.segm_loss.fake_value(densepose_predictor_outputs),
        }

    def produce_densepose_losses_uv(
        self,
        proposals_with_gt: List[Instances],
        densepose_predictor_outputs: Any,
        packed_annotations: Any,
        interpolator: BilinearInterpolationHelper,
        j_valid_fg: torch.Tensor,
    ) -> LossDict:
        u_gt = packed_annotations.u_gt[j_valid_fg]
        u_est = interpolator.extract_at_points(densepose_predictor_outputs.u)[j_valid_fg]
        v_gt = packed_annotations.v_gt[j_valid_fg]
        v_est = interpolator.extract_at_points(densepose_predictor_outputs.v)[j_valid_fg]
        return {
            "loss_densepose_U": F.smooth_l1_loss(u_est, u_gt, reduction="sum") * self.w_points,
            "loss_densepose_V": F.smooth_l1_loss(v_est, v_gt, reduction="sum") * self.w_points,
        }

    def produce_densepose_losses_segm(
        self,
        proposals_with_gt: List[Instances],
        densepose_predictor_outputs: Any,
        packed_annotations: Any,
        interpolator: BilinearInterpolationHelper,
        j_valid_fg: torch.Tensor,
    ) -> LossDict:
        fine_segm_gt = packed_annotations.fine_segm_labels_gt[interpolator.j_valid]
        fine_segm_est = interpolator.extract_all_channels_at_points(
            densepose_predictor_outputs.fine_segm
        )[interpolator.j_valid, :]
        return {
            "loss_densepose_I": F.cross_entropy(fine_segm_est, fine_segm_gt.long()) * self.w_part,
            "loss_densepose_S": self.segm_loss(
                proposals_with_gt, densepose_predictor_outputs, packed_annotations
            )
            * self.w_segm,
        }


@DENSEPOSE_LOSS_REGISTRY.register()
class DensePoseChartWithConfidenceLoss(DensePoseChartLoss):
    def __init__(self, cfg: CfgNode):
        super().__init__(cfg)
        self.confidence_model_cfg = DensePoseConfidenceModelConfig.from_cfg(cfg)
        uv_confidence = self.confidence_model_cfg.uv_confidence
        if uv_confidence.type == DensePoseUVConfidenceType.IID_ISO:
            self.uv_loss_with_confidences = IIDIsotropicGaussianUVLoss(uv_confidence.epsilon)
        elif uv_confidence.type == DensePoseUVConfidenceType.INDEP_ANISO:
            self.uv_loss_with_confidences = IndepAnisotropicGaussianUVLoss(uv_confidence.epsilon)

    def _confidence_names(self):
        """Names of the outputs the UV loss takes beside u and v; None for the plain losses."""
        uv_confidence = self.confidence_model_cfg.uv_confidence
        if uv_confidence.enabled:
            if uv_confidence.type == DensePoseUVConfidenceType.IID_ISO:
                return ["sigma_2"]
            if uv_confidence.type == DensePoseUVConfidenceType.INDEP_ANISO:
                return ["sigma_2", "kappa_u", "kappa_v"]
        return None

    def produce_fake_densepose_losses_uv(self, densepose_predictor_outputs: Any) -> LossDict:
        if not self.confidence_model_cfg.uv_confidence.enabled:
            return super().produce_fake_densepose_losses_uv(densepose_predictor_outputs)
        loss_uv = (densepose_predictor_outputs.u.sum() + densepose_predictor_outputs.v.sum()) * 0
        names = self._confidence_names()
        if names:
            loss_uv += sum(getattr(densepose_predictor_outputs, name).sum() for name in names) * 0
        return {"loss_densepose_UV": loss_uv}

    def produce_densepose_losses_uv(
        self,
        proposals_with_gt: List[Instances],
        densepose_predictor_outputs: Any,
        packed_annotations: Any,
        interpolator: BilinearInterpolationHelper,
        j_valid_fg: torch.Tensor,
    ) -> LossDict:
        names = self._confidence_names()
        if names is None:
            return super().produce_densepose_losses_uv(
                proposals_with_gt,
                densepose_predictor_outputs,
                packed_annotations,
                interpolator,
                j_valid_fg,
            )
        estimates = [
            interpolator.extract_at_points(getattr(densepose_predictor_outputs, name))[j_valid_fg]
            for name in ["u", "v"] + names
        ]
        loss_uv = self.uv_loss_with_confidences(
            *estimates, packed_annotations.u_gt[j_valid_fg], packed_annotations.v_gt[j_valid_fg]
        )
        return {"loss_densepose_UV": loss_uv * self.w_points}


class IIDIsotropicGaussianUVLoss(nn.Module):
    """
    Negative log likelihood of UV residuals with the covariances sigma_i^2 I
    (Neverova et al., "Correlated Uncertainty for Learning Dense
    Correspondences from Noisy Labels", NeurIPS 2019).
    """

    def __init__(self, sigma_lower_bound: float):
        super().__init__()
        self.sigma_lower_bound = sigma_lower_bound
        self.log2pi = math.log(2 * math.pi)

    def forward(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        sigma_u: torch.Tensor,
        target_u: torch.Tensor,
        target_v: torch.Tensor,
    ):
        # sigma_u is the raw estimate of sigma^2, made positive here
        sigma2 = F.softplus(sigma_u) + self.sigma_lower_bound
        delta_t_delta = (u - target_u) ** 2 + (v - target_v) ** 2
        loss = 0.5 * (self.log2pi + 2 * torch.log(sigma2) + delta_t_delta / sigma2)
        return loss.sum()


class IndepAnisotropicGaussianUVLoss(nn.Module):
    """The same for the covariances sigma_i^2 I + r_i r_i^T, r_i = (kappa_u, kappa_v)."""

    def __init__(self, sigma_lower_bound: float):
        super().__init__()
        self.sigma_lower_bound = sigma_lower_bound
        self.log2pi = math.log(2 * math.pi)

    def forward(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        sigma_u: torch.Tensor,
        kappa_u_est: torch.Tensor,
        kappa_v_est: torch.Tensor,
        target_u: torch.Tensor,
        target_v: torch.Tensor,
    ):
        sigma2 = F.softplus(sigma_u) + self.sigma_lower_bound
        r_sqnorm2 = kappa_u_est**2 + kappa_v_est**2
        delta_u = u - target_u
        delta_v = v - target_v
        delta_sqnorm = delta_u**2 + delta_v**2
        delta_r_sqnorm = (delta_u * kappa_u_est + delta_v * kappa_v_est) ** 2
        denom2 = sigma2 * (sigma2 + r_sqnorm2)
        loss = 0.5 * (
            self.log2pi + torch.log(denom2) + delta_sqnorm / sigma2 - delta_r_sqnorm / denom2
        )
        return loss.sum()
