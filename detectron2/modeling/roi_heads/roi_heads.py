import inspect
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
import torch
from torch import nn

from detectron2.config.config import configurable
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.layers.wrappers import nonzero_tuple
from detectron2.structures.boxes import Boxes, pairwise_iou
from detectron2.structures.image_list import ImageList
from detectron2.structures.instances import Instances
from detectron2.utils.events import get_event_storage
from detectron2.utils.registry import Registry

from ..backbone.resnet import BottleneckBlock, ResNet
from ..matcher import Matcher
from ..poolers import ROIPooler
from ..proposal_generator.proposal_utils import add_ground_truth_to_proposals
from ..sampling import subsample_labels
from .box_head import build_box_head
from .fast_rcnn import FastRCNNOutputLayers
from .keypoint_head import build_keypoint_head
from .mask_head import build_mask_head

# Entries are called as obj(cfg, input_shape) and return an ROIHeads.
ROI_HEADS_REGISTRY = Registry("ROI_HEADS")

logger = logging.getLogger(__name__)


def build_roi_heads(cfg, input_shape):
    return ROI_HEADS_REGISTRY.get(cfg.MODEL.ROI_HEADS.NAME)(cfg, input_shape)


def select_foreground_proposals(
    proposals: List[Instances], bg_label: int
) -> Tuple[List[Instances], List[torch.Tensor]]:
    """Returns the proposals whose gt_classes is neither -1 nor bg_label, and the masks used."""
    assert isinstance(proposals, (list, tuple))
    assert isinstance(proposals[0], Instances)
    assert proposals[0].has("gt_classes")
    masks = [(p.gt_classes != -1) & (p.gt_classes != bg_label) for p in proposals]
    return [p[m.nonzero().squeeze(1)] for p, m in zip(proposals, masks)], masks


def select_proposals_with_visible_keypoints(proposals: List[Instances]) -> List[Instances]:
    """Keeps the proposals whose box contains at least one visible gt keypoint."""
    ret = []
    counts = []
    for p in proposals:
        if len(p) == 0:
            ret.append(p)
            continue
        kpts = p.gt_keypoints.tensor  # (R, K, 3) of x, y, visibility
        x, y = kpts[:, :, 0], kpts[:, :, 1]
        box = p.proposal_boxes.tensor.unsqueeze(dim=1)
        inside = (x >= box[:, :, 0]) & (x <= box[:, :, 2])
        inside &= (y >= box[:, :, 1]) & (y <= box[:, :, 3])
        idxs = nonzero_tuple((inside & (kpts[:, :, 2] >= 1)).any(dim=1))[0]
        counts.append(idxs.numel())
        ret.append(p[idxs])
    get_event_storage().put_scalar("keypoint_head/num_fg_samples", np.mean(counts))
    return ret


def _build_pooler(cfg, input_shape, head_cfg):
    """The ROIPooler of a head's POOLER_* settings and the shape of its output."""
    in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
    size = head_cfg.POOLER_RESOLUTION
    pooler = ROIPooler(
        output_size=size,
        scales=tuple(1.0 / input_shape[f].stride for f in in_features),
        sampling_ratio=head_cfg.POOLER_SAMPLING_RATIO,
        pooler_type=head_cfg.POOLER_TYPE,
    )
    return pooler, ShapeSpec(channels=input_shape[in_features[0]].channels, height=size, width=size)


def _box_head_args(cfg, input_shape, predictor_cls=FastRCNNOutputLayers):
    pooler, shape = _build_pooler(cfg, input_shape, cfg.MODEL.ROI_BOX_HEAD)
    box_head = build_box_head(cfg, shape)
    return {
        "box_in_features": cfg.MODEL.ROI_HEADS.IN_FEATURES,
        "box_pooler": pooler,
        "box_head": box_head,
        "box_predictor": predictor_cls(cfg, box_head.output_shape),
    }


def _extra_head_args(cfg, input_shape, name, head_cfg, build):
    in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
    if head_cfg.POOLER_TYPE:
        pooler, shape = _build_pooler(cfg, input_shape, head_cfg)
    else:  # the head gets the feature maps themselves
        pooler, shape = None, {f: input_shape[f] for f in in_features}
    return {
        f"{name}_in_features": in_features,
        f"{name}_pooler": pooler,
        f"{name}_head": build(cfg, shape),
    }


class ROIHeads(torch.nn.Module):
    @configurable
    def __init__(
        self,
        *,
        num_classes,
        batch_size_per_image,
        positive_fraction,
        proposal_matcher,
        proposal_append_gt=True,
    ):
        super().__init__()
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction
        self.num_classes = num_classes
        self.proposal_matcher = proposal_matcher
        self.proposal_append_gt = proposal_append_gt

    @classmethod
    def from_config(cls, cfg):
        heads = cfg.MODEL.ROI_HEADS
        return {
            "batch_size_per_image": heads.BATCH_SIZE_PER_IMAGE,
            "positive_fraction": heads.POSITIVE_FRACTION,
            "num_classes": heads.NUM_CLASSES,
            "proposal_append_gt": heads.PROPOSAL_APPEND_GT,
            "proposal_matcher": Matcher(
                heads.IOU_THRESHOLDS, heads.IOU_LABELS, allow_low_quality_matches=False
            ),
        }

    def _sample_proposals(
        self, matched_idxs: torch.Tensor, matched_labels: torch.Tensor, gt_classes: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns the indices of the sampled proposals and their classes: num_classes for
        background, -1 for ignored. matched_labels is the matcher's 1 / 0 / -1 per proposal.
        """
        if gt_classes.numel() > 0:
            gt_classes = gt_classes[matched_idxs]
            gt_classes[matched_labels == 0] = self.num_classes
            gt_classes[matched_labels == -1] = -1
        else:
            gt_classes = torch.zeros_like(matched_idxs) + self.num_classes
        fg, bg = subsample_labels(
            gt_classes, self.batch_size_per_image, self.positive_fraction, self.num_classes
        )
        sampled = torch.cat([fg, bg], dim=0)
        return sampled, gt_classes[sampled]

    def _label_and_sample(self, proposals, targets, iou, gt_fields=None):
        """
        gt_fields: the target fields copied to the sampled proposals; None copies every
        "gt_" field the proposals do not have yet.
        """
        if self.proposal_append_gt:
            proposals = add_ground_truth_to_proposals(targets, proposals)
        sampled_proposals = []
        num_fg = []
        num_bg = []
        for props, tgt in zip(proposals, targets):
            matched_idxs, matched_labels = self.proposal_matcher(
                iou(tgt.gt_boxes, props.proposal_boxes)
            )
            sampled, gt_classes = self._sample_proposals(
                matched_idxs, matched_labels, tgt.gt_classes
            )
            props = props[sampled]
            props.gt_classes = gt_classes
            # Without ground truth every proposal is background and gets no other gt field.
            if len(tgt) > 0:
                matched = matched_idxs[sampled]
                fields = tgt.get_fields()
                names = gt_fields
                if names is None:
                    names = [n for n in fields if n.startswith("gt_") and not props.has(n)]
                for name in names:
                    props.set(name, fields[name][matched])
            num_bg.append((gt_classes == self.num_classes).sum().item())
            num_fg.append(gt_classes.numel() - num_bg[-1])
            sampled_proposals.append(props)

        storage = get_event_storage()
        storage.put_scalar("roi_head/num_fg_samples", np.mean(num_fg))
        storage.put_scalar("roi_head/num_bg_samples", np.mean(num_bg))
        return sampled_proposals

    @torch.no_grad()
    def label_and_sample_proposals(
        self, proposals: List[Instances], targets: List[Instances]
    ) -> List[Instances]:
        """Returns per image a sample of the proposals with the gt fields of their matches."""
        return self._label_and_sample(proposals, targets, pairwise_iou)

    def forward(
        self,
        images: ImageList,
        features: Dict[str, torch.Tensor],
        proposals: List[Instances],
        targets: Optional[List[Instances]] = None,
    ) -> Tuple[List[Instances], Dict[str, torch.Tensor]]:
        """Returns (predicted instances, losses); the losses are empty outside training."""
        raise NotImplementedError()


@ROI_HEADS_REGISTRY.register()
class Res5ROIHeads(ROIHeads):
    @configurable
    def __init__(
        self,
        *,
        in_features: List[str],
        pooler: ROIPooler,
        res5: nn.Module,
        box_predictor: nn.Module,
        mask_head: Optional[nn.Module] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.in_features = in_features
        self.pooler = pooler
        if isinstance(res5, (list, tuple)):
            res5 = nn.Sequential(*res5)
        self.res5 = res5
        self.box_predictor = box_predictor
        self.mask_on = mask_head is not None
        if self.mask_on:
            self.mask_head = mask_head

    @classmethod
    def from_config(cls, cfg, input_shape):
        ret = super().from_config(cfg)
        ret["in_features"] = cfg.MODEL.ROI_HEADS.IN_FEATURES
        assert not cfg.MODEL.KEYPOINT_ON
        assert len(ret["in_features"]) == 1
        ret["pooler"], pooled = _build_pooler(cfg, input_shape, cfg.MODEL.ROI_BOX_HEAD)

        # a subclass may still define the builder as a plain method
        if not inspect.ismethod(cls._build_res5_block):
            logger.warning(
                "The behavior of _build_res5_block may change. "
                "Please do not depend on private methods."
            )
            cls._build_res5_block = classmethod(cls._build_res5_block)
        ret["res5"], out_channels = cls._build_res5_block(cfg)
        ret["box_predictor"] = FastRCNNOutputLayers(
            cfg, ShapeSpec(channels=out_channels, height=1, width=1)
        )
        if cfg.MODEL.MASK_ON:
            ret["mask_head"] = build_mask_head(
                cfg, ShapeSpec(channels=out_channels, width=pooled.width, height=pooled.height)
            )
        return ret

    @classmethod
    def _build_res5_block(cls, cfg):
        resnets = cfg.MODEL.RESNETS
        factor = 2**3  # res5 has 8 times the channels of res2
        out_channels = resnets.RES2_OUT_CHANNELS * factor
        assert not resnets.DEFORM_ON_PER_STAGE[
            -1
        ], "Deformable conv is not yet supported in res5 head."
        blocks = ResNet.make_stage(
            BottleneckBlock,
            3,
            stride_per_block=[2, 1, 1],
            in_channels=out_channels // 2,
            bottleneck_channels=resnets.NUM_GROUPS * resnets.WIDTH_PER_GROUP * factor,
            out_channels=out_channels,
            num_groups=resnets.NUM_GROUPS,
            norm=resnets.NORM,
            stride_in_1x1=resnets.STRIDE_IN_1X1,
        )
        return nn.Sequential(*blocks), out_channels

    def _shared_roi_transform(self, features: List[torch.Tensor], boxes: List[Boxes]):
        return self.res5(self.pooler(features, boxes))

    def forward(
        self,
        images: ImageList,
        features: Dict[str, torch.Tensor],
        proposals: List[Instances],
        targets: Optional[List[Instances]] = None,
    ):
        if self.training:
            assert targets
            proposals = self.label_and_sample_proposals(proposals, targets)

        box_features = self._shared_roi_transform(
            [features[f] for f in self.in_features], [p.proposal_boxes for p in proposals]
        )
        predictions = self.box_predictor(box_features.mean(dim=[2, 3]))

        if self.training:
            losses = self.box_predictor.losses(predictions, proposals)
            if self.mask_on:
                proposals, fg_masks = select_foreground_proposals(proposals, self.num_classes)
                # the mask head reuses the box features of the foreground proposals
                losses.update(self.mask_head(box_features[torch.cat(fg_masks, dim=0)], proposals))
            return [], losses
        else:
            pred_instances, _ = self.box_predictor.inference(predictions, proposals)
            pred_instances = self.forward_with_given_boxes(features, pred_instances)
            return pred_instances, {}

    def forward_with_given_boxes(
        self, features: Dict[str, torch.Tensor], instances: List[Instances]
    ) -> List[Instances]:
        assert not self.training
        assert instances[0].has("pred_boxes") and instances[0].has("pred_classes")
        if self.mask_on:
            pooled = self._shared_roi_transform(
                [features[f] for f in self.in_features], [x.pred_boxes for x in instances]
            )
            return self.mask_head(pooled, instances)
        else:
            return instances


@ROI_HEADS_REGISTRY.register()
class StandardROIHeads(ROIHeads):
    @configurable
    def __init__(
        self,
        *,
        box_in_features: List[str],
        box_pooler: ROIPooler,
        box_head: nn.Module,
        box_predictor: nn.Module,
        mask_in_features: Optional[List[str]] = None,
        mask_pooler: Optional[ROIPooler] = None,
        mask_head: Optional[nn.Module] = None,
        keypoint_in_features: Optional[List[str]] = None,
        keypoint_pooler: Optional[ROIPooler] = None,
        keypoint_head: Optional[nn.Module] = None,
        train_on_pred_boxes: bool = False,
        **kwargs,
    ):
        """
        A mask or keypoint head is used when its in_features are given; without a pooler
        it receives the dict of feature maps instead of pooled regions.
        """
        super().__init__(**kwargs)
        self.in_features = self.box_in_features = box_in_features
        self.box_pooler = box_pooler
        self.box_head = box_head
        self.box_predictor = box_predictor

        self.mask_on = mask_in_features is not None
        if self.mask_on:
            self.mask_in_features = mask_in_features
            self.mask_pooler = mask_pooler
            self.mask_head = mask_head

        self.keypoint_on = keypoint_in_features is not None
        if self.keypoint_on:
            self.keypoint_in_features = keypoint_in_features
            self.keypoint_pooler = keypoint_pooler
            self.keypoint_head = keypoint_head

        self.train_on_pred_boxes = train_on_pred_boxes

    @classmethod
    def from_config(cls, cfg, input_shape):
        ret = super().from_config(cfg)
        ret["train_on_pred_boxes"] = cfg.MODEL.ROI_BOX_HEAD.TRAIN_ON_PRED_BOXES
        # A subclass that defines one of these as a plain method builds that head itself.
        for init in (cls._init_box_head, cls._init_mask_head, cls._init_keypoint_head):
            if inspect.ismethod(init):
                ret.update(init(cfg, input_shape))
        return ret

    @classmethod
    def _init_box_head(cls, cfg, input_shape):
        channels = [input_shape[f].channels for f in cfg.MODEL.ROI_HEADS.IN_FEATURES]
        assert len(set(channels)) == 1, channels
        return _box_head_args(cfg, input_shape)

    @classmethod
    def _init_mask_head(cls, cfg, input_shape):
        if not cfg.MODEL.MASK_ON:
            return {}
        return _extra_head_args(cfg, input_shape, "mask", cfg.MODEL.ROI_MASK_HEAD, build_mask_head)

    @classmethod
    def _init_keypoint_head(cls, cfg, input_shape):
        if not cfg.MODEL.KEYPOINT_ON:
            return {}
        return _extra_head_args(
            cfg, input_shape, "keypoint", cfg.MODEL.ROI_KEYPOINT_HEAD, build_keypoint_head
        )

    def forward(
        self,
        images: ImageList,
        features: Dict[str, torch.Tensor],
        proposals: List[Instances],
        targets: Optional[List[Instances]] = None,
    ) -> Tuple[List[Instances], Dict[str, torch.Tensor]]:
        if self.training:
            assert targets, "'targets' argument is required during training"
            proposals = self.label_and_sample_proposals(proposals, targets)
            losses = self._forward_box(features, proposals)
            # the box head may have replaced the proposal boxes (train_on_pred_boxes)
            losses.update(self._forward_mask(features, proposals))
            losses.update(self._forward_keypoint(features, proposals))
            return proposals, losses
        else:
            pred_instances = self._forward_box(features, proposals)
            pred_instances = self.forward_with_given_boxes(features, pred_instances)
            return pred_instances, {}

    def forward_with_given_boxes(
        self, features: Dict[str, torch.Tensor], instances: List[Instances]
    ) -> List[Instances]:
        assert not self.training
        assert instances[0].has("pred_boxes") and instances[0].has("pred_classes")
        instances = self._forward_mask(features, instances)
        return self._forward_keypoint(features, instances)

    def _forward_box(self, features: Dict[str, torch.Tensor], proposals: List[Instances]):
        """Returns the box losses in training, the predicted instances otherwise."""
        pooled = self.box_pooler(
            [features[f] for f in self.box_in_features], [x.proposal_boxes for x in proposals]
        )
        predictions = self.box_predictor(self.box_head(pooled))

        if self.training:
            losses = self.box_predictor.losses(predictions, proposals)
            if self.train_on_pred_boxes:
                with torch.no_grad():
                    pred_boxes = self.box_predictor.predict_boxes_for_gt_classes(
                        predictions, proposals
                    )
                    for props, boxes in zip(proposals, pred_boxes):
                        props.proposal_boxes = Boxes(boxes)
            return losses
        else:
            pred_instances, _ = self.box_predictor.inference(predictions, proposals)
            return pred_instances

    def _forward_mask(self, features: Dict[str, torch.Tensor], instances: List[Instances]):
        if not self.mask_on:
            return {} if self.training else instances

        if self.training:
            instances, _ = select_foreground_proposals(instances, self.num_classes)

        if self.mask_pooler is not None:
            maps = [features[f] for f in self.mask_in_features]
            boxes = [x.proposal_boxes if self.training else x.pred_boxes for x in instances]
            features = self.mask_pooler(maps, boxes)
        else:
            features = {f: features[f] for f in self.mask_in_features}
        return self.mask_head(features, instances)

    def _forward_keypoint(self, features: Dict[str, torch.Tensor], instances: List[Instances]):
        if not self.keypoint_on:
            return {} if self.training else instances

        if self.training:
            instances, _ = select_foreground_proposals(instances, self.num_classes)
            instances = select_proposals_with_visible_keypoints(instances)

        if self.keypoint_pooler is not None:
            maps = [features[f] for f in self.keypoint_in_features]
            boxes = [x.proposal_boxes if self.training else x.pred_boxes for x in instances]
            features = self.keypoint_pooler(maps, boxes)
        else:
            features = {f: features[f] for f in self.keypoint_in_features}
        return self.keypoint_head(features, instances)


from . import cascade_rcnn, rotated_fast_rcnn  # noqa: F401,E402  (registers their heads)
