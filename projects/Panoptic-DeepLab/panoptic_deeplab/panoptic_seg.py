# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
from typing import Callable, Dict, List, Union
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.data.catalog import MetadataCatalog
from detectron2.layers import ShapeSpec
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone
from detectron2.modeling.meta_arch.semantic_seg import SEM_SEG_HEADS_REGISTRY, build_sem_seg_head
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.projects.deeplab import DeepLabV3PlusHead
from detectron2.projects.deeplab.semantic_seg import (
    conv_pair,
    deeplab_head_config,
    make_loss,
    make_predictor,
    upsample,
)
from detectron2.structures.masks import BitMasks
from detectron2.structures import ImageList, Instances
from detectron2.utils.registry import Registry

from .post_processing import get_panoptic_segmentation

__all__ = ["PanopticDeepLab", "INS_EMBED_BRANCHES_REGISTRY", "build_ins_embed_branch"]


INS_EMBED_BRANCHES_REGISTRY = Registry("INS_EMBED_BRANCHES")


@META_ARCH_REGISTRY.register()
class PanopticDeepLab(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.backbone = build_backbone(cfg)
        self.sem_seg_head = build_sem_seg_head(cfg, self.backbone.output_shape())
        self.ins_embed_head = build_ins_embed_branch(cfg, self.backbone.output_shape())
        self.register_buffer("pixel_mean", torch.tensor(cfg.MODEL.PIXEL_MEAN).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(cfg.MODEL.PIXEL_STD).view(-1, 1, 1), False)
        self.meta = MetadataCatalog.get(cfg.DATASETS.TRAIN[0])
        post = cfg.MODEL.PANOPTIC_DEEPLAB
        self.stuff_area = post.STUFF_AREA
        self.threshold = post.CENTER_THRESHOLD
        self.nms_kernel = post.NMS_KERNEL
        self.top_k = post.TOP_K_INSTANCE
        self.predict_instances = post.PREDICT_INSTANCES
        self.use_depthwise_separable_conv = post.USE_DEPTHWISE_SEPARABLE_CONV
        assert (
            cfg.MODEL.SEM_SEG_HEAD.USE_DEPTHWISE_SEPARABLE_CONV == post.USE_DEPTHWISE_SEPARABLE_CONV
        )
        self.size_divisibility = post.SIZE_DIVISIBILITY
        self.benchmark_network_speed = post.BENCHMARK_NETWORK_SPEED

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs):
        """
        Args:
            batched_inputs (list[dict]): one dict per image with "image" (C, H, W) and, for
                training, the targets of PanopticDeepLabTargetGenerator; "height" and
                "width" give the output resolution in inference.

        Returns:
            The dict of losses in training. Otherwise a list of dicts with "sem_seg",
            "panoptic_seg" and, if predict_instances and any is found, "instances".
        """
        size_divisibility = (
            self.size_divisibility
            if self.size_divisibility > 0
            else self.backbone.size_divisibility
        )

        def batch(key, pad_value=0.0):
            tensors = [x[key].to(self.device) for x in batched_inputs]
            return ImageList.from_tensors(tensors, size_divisibility, pad_value).tensor

        images = [
            (x["image"].to(self.device) - self.pixel_mean) / self.pixel_std for x in batched_inputs
        ]
        images = ImageList.from_tensors(images, size_divisibility)
        features = self.backbone(images.tensor)

        first = batched_inputs[0]
        targets = weights = None
        if "sem_seg" in first:
            targets = batch("sem_seg", self.sem_seg_head.ignore_value)
            if "sem_seg_weights" in first:
                weights = batch("sem_seg_weights")
        sem_seg_results, sem_seg_losses = self.sem_seg_head(features, targets, weights)

        ins_targets = [None] * 4
        if "center" in first and "offset" in first:
            ins_targets = [
                batch("center").unsqueeze(1),
                batch("center_weights"),
                batch("offset"),
                batch("offset_weights"),
            ]
        center_results, offset_results, center_losses, offset_losses = self.ins_embed_head(
            features, *ins_targets
        )

        if self.training:
            return {**sem_seg_losses, **center_losses, **offset_losses}
        if self.benchmark_network_speed:
            return []

        thing_ids = self.meta.thing_dataset_id_to_contiguous_id.values()
        label_divisor = self.meta.label_divisor
        processed_results = []
        for sem_seg_result, center_result, offset_result, input_per_image, image_size in zip(
            sem_seg_results, center_results, offset_results, batched_inputs, images.image_sizes
        ):
            height = input_per_image.get("height")
            width = input_per_image.get("width")
            r = sem_seg_postprocess(sem_seg_result, image_size, height, width)
            c = sem_seg_postprocess(center_result, image_size, height, width)
            o = sem_seg_postprocess(offset_result, image_size, height, width)
            panoptic_image, _ = get_panoptic_segmentation(
                r.argmax(dim=0, keepdim=True),
                c,
                o,
                thing_ids=thing_ids,
                label_divisor=label_divisor,
                stuff_area=self.stuff_area,
                void_label=-1,
                threshold=self.threshold,
                nms_kernel=self.nms_kernel,
                top_k=self.top_k,
            )
            panoptic_image = panoptic_image.squeeze(0)
            result = {"sem_seg": r, "panoptic_seg": (panoptic_image, None)}
            processed_results.append(result)
            if not self.predict_instances:
                continue

            semantic_prob = F.softmax(r, dim=0)
            instances = []
            for panoptic_label in np.unique(panoptic_image.cpu().numpy()):
                pred_class = panoptic_label // label_divisor
                if panoptic_label == -1 or pred_class not in list(thing_ids):
                    continue
                instance = Instances((height, width))
                # Contiguous class id, as the evaluation expects.
                instance.pred_classes = torch.tensor([pred_class], device=panoptic_image.device)
                mask = panoptic_image == panoptic_label
                instance.pred_masks = mask.unsqueeze(0)
                # Score: mean semantic probability times the center probability at the mask center.
                sem_score = torch.mean(semantic_prob[pred_class, ...][mask])
                ys, xs = torch.nonzero(mask).float().unbind(1)
                center_score = c[0, int(ys.mean().item()), int(xs.mean().item())]
                instance.scores = torch.tensor(
                    [sem_score * center_score], device=panoptic_image.device
                )
                instance.pred_boxes = BitMasks(instance.pred_masks).get_bounding_boxes()
                instances.append(instance)
            if len(instances) > 0:
                result["instances"] = Instances.cat(instances)

        return processed_results


@SEM_SEG_HEADS_REGISTRY.register()
class PanopticDeepLabSemSegHead(DeepLabV3PlusHead):
    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        decoder_channels: List[int],
        norm: Union[str, Callable],
        head_channels: int,
        loss_weight: float,
        loss_type: str,
        loss_top_k: float,
        ignore_value: int,
        num_classes: int,
        **kwargs,
    ):
        """
        `head_channels` is the width of the convolutions between the decoder and the
        predictor, `loss_top_k` the share of hardest pixels of the "hard_pixel_mining" loss.
        """
        super().__init__(
            input_shape,
            decoder_channels=decoder_channels,
            norm=norm,
            ignore_value=ignore_value,
            **kwargs,
        )
        assert self.decoder_only

        self.loss_weight = loss_weight
        self.head = conv_pair(
            decoder_channels[0],
            decoder_channels[0],
            head_channels,
            norm,
            self.use_depthwise_separable_conv,
        )
        self.predictor = make_predictor(head_channels, num_classes)
        self.loss = make_loss(loss_type, ignore_value, loss_top_k)

    @classmethod
    def from_config(cls, cfg, input_shape):
        ret = super().from_config(cfg, input_shape)
        ret["head_channels"] = cfg.MODEL.SEM_SEG_HEAD.HEAD_CHANNELS
        ret["loss_top_k"] = cfg.MODEL.SEM_SEG_HEAD.LOSS_TOP_K
        return ret

    def forward(self, features, targets=None, weights=None):
        y = self.layers(features)
        if self.training:
            return None, self.losses(y, targets, weights)
        return upsample(y, self.common_stride), {}

    def layers(self, features):
        assert self.decoder_only
        return self.predictor(self.head(super().layers(features)))

    def losses(self, predictions, targets, weights=None):
        loss = self.loss(upsample(predictions, self.common_stride), targets, weights)
        return {"loss_sem_seg": loss * self.loss_weight}


def build_ins_embed_branch(cfg, input_shape):
    return INS_EMBED_BRANCHES_REGISTRY.get(cfg.MODEL.INS_EMBED_HEAD.NAME)(cfg, input_shape)


def _weighted_mean(loss, weights):
    loss = loss * weights
    if weights.sum() > 0:
        return loss.sum() / weights.sum()
    return loss.sum() * 0


@INS_EMBED_BRANCHES_REGISTRY.register()
class PanopticDeepLabInsEmbedHead(DeepLabV3PlusHead):
    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        decoder_channels: List[int],
        norm: Union[str, Callable],
        head_channels: int,
        center_loss_weight: float,
        offset_loss_weight: float,
        **kwargs,
    ):
        super().__init__(input_shape, decoder_channels=decoder_channels, norm=norm, **kwargs)
        assert self.decoder_only

        self.center_loss_weight = center_loss_weight
        self.offset_loss_weight = offset_loss_weight
        channels = decoder_channels[0]
        self.center_head = conv_pair(channels, channels, head_channels, norm, False)
        self.center_predictor = make_predictor(head_channels, 1)
        self.offset_head = conv_pair(
            channels, channels, head_channels, norm, self.use_depthwise_separable_conv
        )
        self.offset_predictor = make_predictor(head_channels, 2)

        self.center_loss = nn.MSELoss(reduction="none")
        self.offset_loss = nn.L1Loss(reduction="none")

    @classmethod
    def from_config(cls, cfg, input_shape):
        head = cfg.MODEL.INS_EMBED_HEAD
        return dict(
            deeplab_head_config(cfg, head, input_shape),
            head_channels=head.HEAD_CHANNELS,
            center_loss_weight=head.CENTER_LOSS_WEIGHT,
            offset_loss_weight=head.OFFSET_LOSS_WEIGHT,
        )

    def forward(
        self,
        features,
        center_targets=None,
        center_weights=None,
        offset_targets=None,
        offset_weights=None,
    ):
        """
        Returns (None, None, center losses, offset losses) in training, else
        (center heatmap, offsets in pixels, {}, {}).
        """
        center, offset = self.layers(features)
        if self.training:
            return (
                None,
                None,
                self.center_losses(center, center_targets, center_weights),
                self.offset_losses(offset, offset_targets, offset_weights),
            )
        stride = self.common_stride
        return upsample(center, stride), upsample(offset, stride) * stride, {}, {}

    def layers(self, features):
        assert self.decoder_only
        y = super().layers(features)
        return self.center_predictor(self.center_head(y)), self.offset_predictor(self.offset_head(y))

    def center_losses(self, predictions, targets, weights):
        loss = self.center_loss(upsample(predictions, self.common_stride), targets)
        return {"loss_center": _weighted_mean(loss, weights) * self.center_loss_weight}

    def offset_losses(self, predictions, targets, weights):
        predictions = upsample(predictions, self.common_stride) * self.common_stride
        loss = self.offset_loss(predictions, targets)
        return {"loss_offset": _weighted_mean(loss, weights) * self.offset_loss_weight}
