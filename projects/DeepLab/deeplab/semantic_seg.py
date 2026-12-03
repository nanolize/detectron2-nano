# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Callable, Dict, List, Optional, Tuple, Union
import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import ASPP, Conv2d, DepthwiseSeparableConv2d, ShapeSpec, get_norm
from detectron2.modeling.meta_arch.semantic_seg import SEM_SEG_HEADS_REGISTRY

from .loss import DeepLabCE


def conv_pair(in_channels, mid_channels, out_channels, norm, depthwise_separable):
    """Two 3x3 convs, or one 5x5 depthwise separable conv with the same receptive field."""
    if depthwise_separable:
        return DepthwiseSeparableConv2d(
            in_channels,
            out_channels,
            kernel_size=5,
            padding=2,
            norm1=norm,
            activation1=F.relu,
            norm2=norm,
            activation2=F.relu,
        )
    convs = [
        Conv2d(
            cin,
            cout,
            kernel_size=3,
            padding=1,
            bias=norm == "",
            norm=get_norm(norm, cout),
            activation=F.relu,
        )
        for cin, cout in ((in_channels, mid_channels), (mid_channels, out_channels))
    ]
    for conv in convs:
        weight_init.c2_xavier_fill(conv)
    return nn.Sequential(*convs)


def make_predictor(in_channels, out_channels):
    conv = Conv2d(in_channels, out_channels, kernel_size=1)
    nn.init.normal_(conv.weight, 0, 0.001)
    nn.init.constant_(conv.bias, 0)
    return conv


def make_loss(loss_type, ignore_value, top_k=0.2):
    if loss_type == "cross_entropy":
        return nn.CrossEntropyLoss(reduction="mean", ignore_index=ignore_value)
    if loss_type == "hard_pixel_mining":
        return DeepLabCE(ignore_label=ignore_value, top_k_percent_pixels=top_k)
    raise ValueError("Unexpected loss type: %s" % loss_type)


def upsample(x, scale):
    return F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)


def crop_size(cfg):
    if not cfg.INPUT.CROP.ENABLED:
        return None
    assert cfg.INPUT.CROP.TYPE == "absolute"
    return cfg.INPUT.CROP.SIZE


def _pool_kernel(train_size, stride, stride_name):
    if train_size is None:
        return None
    h, w = train_size
    if h % stride or w % stride:
        raise ValueError(f"Crop size need to be divisible by {stride_name} stride.")
    return h // stride, w // stride


def deeplab_head_config(cfg, head_cfg, input_shape):
    """Arguments of DeepLabV3PlusHead that `head_cfg` (a MODEL.*_HEAD node) holds."""
    return dict(
        input_shape={k: v for k, v in input_shape.items() if k in head_cfg.IN_FEATURES},
        project_channels=head_cfg.PROJECT_CHANNELS,
        aspp_dilations=head_cfg.ASPP_DILATIONS,
        aspp_dropout=head_cfg.ASPP_DROPOUT,
        decoder_channels=[head_cfg.CONVS_DIM] * (len(head_cfg.IN_FEATURES) - 1)
        + [head_cfg.ASPP_CHANNELS],
        common_stride=head_cfg.COMMON_STRIDE,
        norm=head_cfg.NORM,
        train_size=crop_size(cfg),
        use_depthwise_separable_conv=cfg.MODEL.SEM_SEG_HEAD.USE_DEPTHWISE_SEPARABLE_CONV,
    )


@SEM_SEG_HEADS_REGISTRY.register()
class DeepLabV3PlusHead(nn.Module):
    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        project_channels: List[int],
        aspp_dilations: List[int],
        aspp_dropout: float,
        decoder_channels: List[int],
        common_stride: int,
        norm: Union[str, Callable],
        train_size: Optional[Tuple],
        loss_weight: float = 1.0,
        loss_type: str = "cross_entropy",
        ignore_value: int = -1,
        num_classes: Optional[int] = None,
        use_depthwise_separable_conv: bool = False,
    ):
        """
        The feature with the largest stride goes through ASPP; the others are low-level
        features, one per entry of `project_channels`. `decoder_channels` has one entry per
        feature, `train_size` is (height, width), and `num_classes=None` builds no predictor.
        """
        super().__init__()
        input_shape = sorted(input_shape.items(), key=lambda x: x[1].stride)
        self.in_features = [k for k, _ in input_shape]
        self.ignore_value = ignore_value
        self.common_stride = common_stride
        self.loss_weight = loss_weight
        self.loss_type = loss_type
        self.decoder_only = num_classes is None
        self.use_depthwise_separable_conv = use_depthwise_separable_conv

        num_low_level = len(input_shape) - 1
        assert len(project_channels) == num_low_level, "Expected {} project_channels, got {}".format(
            num_low_level, len(project_channels)
        )
        assert len(decoder_channels) == len(
            input_shape
        ), "Expected {} decoder_channels, got {}".format(len(input_shape), len(decoder_channels))

        self.decoder = nn.ModuleDict()
        for idx, (name, shape) in enumerate(input_shape):
            if idx == num_low_level:
                project_conv = ASPP(
                    shape.channels,
                    decoder_channels[-1],
                    aspp_dilations,
                    norm=norm,
                    activation=F.relu,
                    pool_kernel_size=_pool_kernel(train_size, shape.stride, "encoder"),
                    dropout=aspp_dropout,
                    use_depthwise_separable_conv=use_depthwise_separable_conv,
                )
                fuse_conv = None
            else:
                project_conv = Conv2d(
                    shape.channels,
                    project_channels[idx],
                    kernel_size=1,
                    bias=norm == "",
                    norm=get_norm(norm, project_channels[idx]),
                    activation=F.relu,
                )
                weight_init.c2_xavier_fill(project_conv)
                fuse_conv = conv_pair(
                    project_channels[idx] + decoder_channels[idx + 1],
                    decoder_channels[idx],
                    decoder_channels[idx],
                    norm,
                    use_depthwise_separable_conv,
                )
            self.decoder[name] = nn.ModuleDict(
                {"project_conv": project_conv, "fuse_conv": fuse_conv}
            )

        if not self.decoder_only:
            self.predictor = make_predictor(decoder_channels[0], num_classes)
            self.loss = make_loss(loss_type, ignore_value)

    @classmethod
    def from_config(cls, cfg, input_shape):
        head = cfg.MODEL.SEM_SEG_HEAD
        return dict(
            deeplab_head_config(cfg, head, input_shape),
            loss_weight=head.LOSS_WEIGHT,
            loss_type=head.LOSS_TYPE,
            ignore_value=head.IGNORE_VALUE,
            num_classes=head.NUM_CLASSES,
        )

    def forward(self, features, targets=None):
        """Returns the decoder feature if decoder_only, (None, losses) in training, else (logits, {})."""
        y = self.layers(features)
        if self.decoder_only:
            return y
        if self.training:
            return None, self.losses(y, targets)
        return upsample(y, self.common_stride), {}

    def layers(self, features):
        for f in self.in_features[::-1]:
            stage = self.decoder[f]
            x = stage["project_conv"](features[f])
            if stage["fuse_conv"] is None:
                y = x
            else:
                y = F.interpolate(y, size=x.size()[2:], mode="bilinear", align_corners=False)
                y = stage["fuse_conv"](torch.cat([x, y], dim=1))
        if not self.decoder_only:
            y = self.predictor(y)
        return y

    def losses(self, predictions, targets):
        loss = self.loss(upsample(predictions, self.common_stride), targets)
        return {"loss_sem_seg": loss * self.loss_weight}


@SEM_SEG_HEADS_REGISTRY.register()
class DeepLabV3Head(nn.Module):
    def __init__(self, cfg, input_shape: Dict[str, ShapeSpec]):
        super().__init__()
        head = cfg.MODEL.SEM_SEG_HEAD
        self.in_features = head.IN_FEATURES
        self.ignore_value = head.IGNORE_VALUE
        self.common_stride = head.COMMON_STRIDE
        self.loss_weight = head.LOSS_WEIGHT
        self.loss_type = head.LOSS_TYPE
        assert len(self.in_features) == 1

        self.aspp = ASPP(
            input_shape[self.in_features[0]].channels,
            head.ASPP_CHANNELS,
            head.ASPP_DILATIONS,
            norm=head.NORM,
            activation=F.relu,
            pool_kernel_size=_pool_kernel(crop_size(cfg), self.common_stride, "output"),
            dropout=head.ASPP_DROPOUT,
            use_depthwise_separable_conv=head.USE_DEPTHWISE_SEPARABLE_CONV,
        )
        self.predictor = make_predictor(head.CONVS_DIM, head.NUM_CLASSES)
        self.loss = make_loss(self.loss_type, self.ignore_value)

    def forward(self, features, targets=None):
        x = self.predictor(self.aspp(features[self.in_features[0]]))
        if self.training:
            return None, self.losses(x, targets)
        return upsample(x, self.common_stride), {}

    losses = DeepLabV3PlusHead.losses
