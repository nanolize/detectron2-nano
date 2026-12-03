# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
from typing import Dict, List, Optional
import fvcore.nn.weight_init as weight_init
import torch
import torch.nn as nn
from torch.nn import functional as F

from detectron2.layers.batch_norm import get_norm
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.layers.wrappers import Conv2d
from detectron2.modeling.poolers import ROIPooler
from detectron2.modeling.roi_heads.roi_heads import (
    ROI_HEADS_REGISTRY,
    StandardROIHeads,
    select_foreground_proposals,
)
from detectron2.structures.image_list import ImageList
from detectron2.structures.instances import Instances

from ..build import (
    build_densepose_data_filter,
    build_densepose_embedder,
    build_densepose_head,
    build_densepose_losses,
    build_densepose_predictor,
)
from ..inference import densepose_inference


class Decoder(nn.Module):
    """
    Semantic segmentation head of Panoptic FPN (https://arxiv.org/abs/1901.02446): merges the
    features of all FPN levels into one output at the common stride.
    """

    def __init__(self, cfg, input_shape: Dict[str, ShapeSpec], in_features):
        super().__init__()
        self.in_features = in_features
        head_cfg = cfg.MODEL.ROI_DENSEPOSE_HEAD
        conv_dims = head_cfg.DECODER_CONV_DIMS
        self.common_stride = head_cfg.DECODER_COMMON_STRIDE
        norm = head_cfg.DECODER_NORM

        self.scale_heads = []
        for in_feature in self.in_features:
            stride = input_shape[in_feature].stride
            head_ops = []
            head_length = max(1, int(np.log2(stride) - np.log2(self.common_stride)))
            for k in range(head_length):
                conv = Conv2d(
                    input_shape[in_feature].channels if k == 0 else conv_dims,
                    conv_dims,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=not norm,
                    norm=get_norm(norm, conv_dims),
                    activation=F.relu,
                )
                weight_init.c2_msra_fill(conv)
                head_ops.append(conv)
                if stride != self.common_stride:
                    head_ops.append(
                        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
                    )
            self.scale_heads.append(nn.Sequential(*head_ops))
            self.add_module(in_feature, self.scale_heads[-1])
        self.predictor = Conv2d(
            conv_dims, head_cfg.DECODER_NUM_CLASSES, kernel_size=1, stride=1, padding=0
        )
        weight_init.c2_msra_fill(self.predictor)

    def forward(self, features: List[torch.Tensor]):
        x = self.scale_heads[0](features[0])
        for head, feature in zip(self.scale_heads[1:], features[1:]):
            x = x + head(feature)
        return self.predictor(x)


@ROI_HEADS_REGISTRY.register()
class DensePoseROIHeads(StandardROIHeads):
    def __init__(self, cfg, input_shape):
        super().__init__(cfg, input_shape)
        self._init_densepose_head(cfg, input_shape)

    def _init_densepose_head(self, cfg, input_shape):
        self.densepose_on = cfg.MODEL.DENSEPOSE_ON
        if not self.densepose_on:
            return
        head_cfg = cfg.MODEL.ROI_DENSEPOSE_HEAD
        self.densepose_data_filter = build_densepose_data_filter(cfg)
        self.use_decoder = head_cfg.DECODER_ON
        # The decoder merges all levels into one feature map at the stride of the first one.
        pooled_features = self.in_features[:1] if self.use_decoder else self.in_features
        in_channels = input_shape[self.in_features[0]].channels
        if self.use_decoder:
            self.decoder = Decoder(cfg, input_shape, self.in_features)
        self.densepose_pooler = ROIPooler(
            output_size=head_cfg.POOLER_RESOLUTION,
            scales=tuple(1.0 / input_shape[k].stride for k in pooled_features),
            sampling_ratio=head_cfg.POOLER_SAMPLING_RATIO,
            pooler_type=head_cfg.POOLER_TYPE,
        )
        self.densepose_head = build_densepose_head(cfg, in_channels)
        self.densepose_predictor = build_densepose_predictor(
            cfg, self.densepose_head.n_out_channels
        )
        self.densepose_losses = build_densepose_losses(cfg)
        self.embedder = build_densepose_embedder(cfg)

    def _forward_densepose(self, features: Dict[str, torch.Tensor], instances: List[Instances]):
        """
        In training `instances` are the proposals and the result is a dict of losses (None when
        no proposal has a DensePose target); in inference they hold the predicted boxes and
        are returned with the field `pred_densepose`.
        """
        if not self.densepose_on:
            return {} if self.training else instances

        features_list = [features[f] for f in self.in_features]
        if self.training:
            proposals, _ = select_foreground_proposals(instances, self.num_classes)
            features_list, proposals = self.densepose_data_filter(features_list, proposals)
            if len(proposals) == 0:
                return None
            boxes = [x.proposal_boxes for x in proposals]
        else:
            boxes = [x.pred_boxes for x in instances]
        if self.use_decoder:
            features_list = [self.decoder(features_list)]
        features_dp = self.densepose_pooler(features_list, boxes)
        if self.training:
            outputs = self.densepose_predictor(self.densepose_head(features_dp))
            return self.densepose_losses(proposals, outputs, embedder=self.embedder)
        outputs = None
        if len(features_dp) > 0:
            outputs = self.densepose_predictor(self.densepose_head(features_dp))
        densepose_inference(outputs, instances)
        return instances

    def forward(
        self,
        images: ImageList,
        features: Dict[str, torch.Tensor],
        proposals: List[Instances],
        targets: Optional[List[Instances]] = None,
    ):
        instances, losses = super().forward(images, features, proposals, targets)
        if self.training:
            losses.update(self._forward_densepose(features, instances))
        return instances, losses

    def forward_with_given_boxes(
        self, features: Dict[str, torch.Tensor], instances: List[Instances]
    ):
        instances = super().forward_with_given_boxes(features, instances)
        return self._forward_densepose(features, instances)
