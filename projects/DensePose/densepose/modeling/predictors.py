# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Any
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config.config import CfgNode
from detectron2.utils.registry import Registry

from ..structures.chart import DensePoseChartPredictorOutput
from ..structures.chart_confidence import decorate_predictor_output_class_with_confidences
from ..structures.cse import DensePoseEmbeddingPredictorOutput
from ..structures.cse_confidence import decorate_cse_predictor_output_class_with_confidences
from .confidence import DensePoseConfidenceModelConfig, DensePoseUVConfidenceType
from .utils import initialize_module_params

DENSEPOSE_PREDICTOR_REGISTRY = Registry("DENSEPOSE_PREDICTOR")


def _lowres_layer(cfg: CfgNode, dim_in: int, dim_out: int) -> nn.ConvTranspose2d:
    kernel_size = cfg.MODEL.ROI_DENSEPOSE_HEAD.DECONV_KERNEL
    return nn.ConvTranspose2d(
        dim_in, dim_out, kernel_size, stride=2, padding=int(kernel_size / 2 - 1)
    )


class _Predictor(nn.Module):
    """Last layers of a DensePose model: head outputs [N, D, H, W] -> upscaled predictions."""

    def interp2d(self, tensor_nchw: torch.Tensor):
        return F.interpolate(
            tensor_nchw, scale_factor=self.scale_factor, mode="bilinear", align_corners=False
        )


@DENSEPOSE_PREDICTOR_REGISTRY.register()
class DensePoseChartPredictor(_Predictor):
    """
    Predicts coarse segmentation [N, K, Hout, Wout] (K = 2 or 15) and, for the 24 body parts
    and the background, fine segmentation and U and V coordinates [N, 25, Hout, Wout].
    """

    def __init__(self, cfg: CfgNode, input_channels: int):
        super().__init__()
        n_segm_chan = cfg.MODEL.ROI_DENSEPOSE_HEAD.NUM_COARSE_SEGM_CHANNELS
        dim_out_patches = cfg.MODEL.ROI_DENSEPOSE_HEAD.NUM_PATCHES + 1
        self.ann_index_lowres = _lowres_layer(cfg, input_channels, n_segm_chan)
        self.index_uv_lowres = _lowres_layer(cfg, input_channels, dim_out_patches)
        self.u_lowres = _lowres_layer(cfg, input_channels, dim_out_patches)
        self.v_lowres = _lowres_layer(cfg, input_channels, dim_out_patches)
        self.scale_factor = cfg.MODEL.ROI_DENSEPOSE_HEAD.UP_SCALE
        initialize_module_params(self)

    def forward(self, head_outputs: torch.Tensor):
        return DensePoseChartPredictorOutput(
            coarse_segm=self.interp2d(self.ann_index_lowres(head_outputs)),
            fine_segm=self.interp2d(self.index_uv_lowres(head_outputs)),
            u=self.interp2d(self.u_lowres(head_outputs)),
            v=self.interp2d(self.v_lowres(head_outputs)),
        )


@DENSEPOSE_PREDICTOR_REGISTRY.register()
class DensePoseEmbeddingPredictor(_Predictor):
    def __init__(self, cfg: CfgNode, input_channels: int):
        super().__init__()
        n_segm_chan = cfg.MODEL.ROI_DENSEPOSE_HEAD.NUM_COARSE_SEGM_CHANNELS
        embed_size = cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE.EMBED_SIZE
        self.coarse_segm_lowres = _lowres_layer(cfg, input_channels, n_segm_chan)
        self.embed_lowres = _lowres_layer(cfg, input_channels, embed_size)
        self.scale_factor = cfg.MODEL.ROI_DENSEPOSE_HEAD.UP_SCALE
        initialize_module_params(self)

    def forward(self, head_outputs):
        embedding = self.interp2d(self.embed_lowres(head_outputs))
        coarse_segm = self.interp2d(self.coarse_segm_lowres(head_outputs))
        return DensePoseEmbeddingPredictorOutput(embedding=embedding, coarse_segm=coarse_segm)


class _ConfidencePredictorMixin:
    """
    Adds confidence estimates (Neverova et al., NeurIPS 2019; Sanakoyeu et al., CVPR 2020) to
    the outputs of the base predictor it is mixed in before; the base needs `interp2d`.
    """

    def __init__(self, cfg: CfgNode, input_channels: int):
        super().__init__(cfg, input_channels)
        self.confidence_model_cfg = DensePoseConfidenceModelConfig.from_cfg(cfg)
        self._initialize_confidence_estimation_layers(cfg, input_channels)
        self._registry = {}
        initialize_module_params(self)

    def _segm_with_confidence(self, lowres_layer, head_outputs, segm):
        """Returns the confidence [N, 1, H, W] and the segmentation scores scaled by it."""
        confidence = (
            F.softplus(self.interp2d(lowres_layer(head_outputs)))
            + self.confidence_model_cfg.segm_confidence.epsilon
        )
        return confidence, segm * torch.repeat_interleave(confidence, segm.shape[1], dim=1)


class DensePoseChartConfidencePredictorMixin(_ConfidencePredictorMixin):
    def _initialize_confidence_estimation_layers(self, cfg: CfgNode, dim_in: int):
        dim_out_patches = cfg.MODEL.ROI_DENSEPOSE_HEAD.NUM_PATCHES + 1
        uv_confidence = self.confidence_model_cfg.uv_confidence
        if uv_confidence.enabled:
            self.sigma_2_lowres = _lowres_layer(cfg, dim_in, dim_out_patches)
            if uv_confidence.type == DensePoseUVConfidenceType.INDEP_ANISO:
                self.kappa_u_lowres = _lowres_layer(cfg, dim_in, dim_out_patches)
                self.kappa_v_lowres = _lowres_layer(cfg, dim_in, dim_out_patches)
        if self.confidence_model_cfg.segm_confidence.enabled:
            self.fine_segm_confidence_lowres = _lowres_layer(cfg, dim_in, 1)
            self.coarse_segm_confidence_lowres = _lowres_layer(cfg, dim_in, 1)

    def forward(self, head_outputs: torch.Tensor):
        base_outputs = super().forward(head_outputs)
        output = self._create_output_instance(base_outputs)
        uv_confidence = self.confidence_model_cfg.uv_confidence
        if uv_confidence.enabled:
            output.sigma_2 = self.interp2d(self.sigma_2_lowres(head_outputs))
            if uv_confidence.type == DensePoseUVConfidenceType.INDEP_ANISO:
                output.kappa_u = self.interp2d(self.kappa_u_lowres(head_outputs))
                output.kappa_v = self.interp2d(self.kappa_v_lowres(head_outputs))
        if self.confidence_model_cfg.segm_confidence.enabled:
            output.fine_segm_confidence, output.fine_segm = self._segm_with_confidence(
                self.fine_segm_confidence_lowres, head_outputs, base_outputs.fine_segm
            )
            output.coarse_segm_confidence, output.coarse_segm = self._segm_with_confidence(
                self.coarse_segm_confidence_lowres, head_outputs, base_outputs.coarse_segm
            )
        return output

    def _create_output_instance(self, base_predictor_outputs: Any):
        output_class = decorate_predictor_output_class_with_confidences(
            type(base_predictor_outputs)
        )
        return output_class(
            **base_predictor_outputs.__dict__,
            coarse_segm_confidence=None,
            fine_segm_confidence=None,
            sigma_1=None,
            sigma_2=None,
            kappa_u=None,
            kappa_v=None,
        )


class DensePoseEmbeddingConfidencePredictorMixin(_ConfidencePredictorMixin):
    def _initialize_confidence_estimation_layers(self, cfg: CfgNode, dim_in: int):
        if self.confidence_model_cfg.segm_confidence.enabled:
            self.coarse_segm_confidence_lowres = _lowres_layer(cfg, dim_in, 1)

    def forward(self, head_outputs: torch.Tensor):
        base_outputs = super().forward(head_outputs)
        output = self._create_output_instance(base_outputs)
        if self.confidence_model_cfg.segm_confidence.enabled:
            output.coarse_segm_confidence, output.coarse_segm = self._segm_with_confidence(
                self.coarse_segm_confidence_lowres, head_outputs, base_outputs.coarse_segm
            )
        return output

    def _create_output_instance(self, base_predictor_outputs: Any):
        output_class = decorate_cse_predictor_output_class_with_confidences(
            type(base_predictor_outputs)
        )
        return output_class(**base_predictor_outputs.__dict__, coarse_segm_confidence=None)


@DENSEPOSE_PREDICTOR_REGISTRY.register()
class DensePoseChartWithConfidencePredictor(
    DensePoseChartConfidencePredictorMixin, DensePoseChartPredictor
):
    pass


@DENSEPOSE_PREDICTOR_REGISTRY.register()
class DensePoseEmbeddingWithConfidencePredictor(
    DensePoseEmbeddingConfidencePredictorMixin, DensePoseEmbeddingPredictor
):
    pass
