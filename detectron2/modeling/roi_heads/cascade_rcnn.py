from typing import List
import torch
from torch import nn
from torch.autograd.function import Function

from detectron2.config.config import configurable
from detectron2.structures.boxes import Boxes, pairwise_iou
from detectron2.structures.instances import Instances
from detectron2.utils.events import get_event_storage

from ..box_regression import Box2BoxTransform
from ..matcher import Matcher
from ..poolers import ROIPooler
from .box_head import build_box_head
from .fast_rcnn import FastRCNNOutputLayers, fast_rcnn_inference
from .roi_heads import ROI_HEADS_REGISTRY, StandardROIHeads, _build_pooler


class _ScaleGradient(Function):
    """Identity whose gradient is multiplied by `scale`."""

    @staticmethod
    def forward(ctx, input, scale):
        ctx.scale = scale
        return input

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.scale, None


@ROI_HEADS_REGISTRY.register()
class CascadeROIHeads(StandardROIHeads):
    @configurable
    def __init__(
        self,
        *,
        box_in_features: List[str],
        box_pooler: ROIPooler,
        box_heads: List[nn.Module],
        box_predictors: List[nn.Module],
        proposal_matchers: List[Matcher],
        **kwargs,
    ):
        """One box head, predictor and matcher per stage; the first matcher labels the proposals."""
        assert "proposal_matcher" not in kwargs, (
            "CascadeROIHeads takes 'proposal_matchers=' for each stage instead "
            "of one 'proposal_matcher='."
        )
        stages = len(box_heads)
        assert len(box_predictors) == stages, f"{len(box_predictors)} != {stages}!"
        assert len(proposal_matchers) == stages, f"{len(proposal_matchers)} != {stages}!"
        super().__init__(
            box_in_features=box_in_features,
            box_pooler=box_pooler,
            box_head=nn.ModuleList(box_heads),
            box_predictor=nn.ModuleList(box_predictors),
            proposal_matcher=proposal_matchers[0],
            **kwargs,
        )
        self.num_cascade_stages = stages
        self.proposal_matchers = proposal_matchers

    @classmethod
    def from_config(cls, cfg, input_shape):
        ret = super().from_config(cfg, input_shape)
        ret.pop("proposal_matcher")
        return ret

    @classmethod
    def _init_box_head(cls, cfg, input_shape):
        in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
        cascade = cfg.MODEL.ROI_BOX_CASCADE_HEAD
        assert len(cascade.BBOX_REG_WEIGHTS) == len(cascade.IOUS)
        assert (
            cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG
        ), "CascadeROIHeads only support class-agnostic regression now!"
        assert cascade.IOUS[0] == cfg.MODEL.ROI_HEADS.IOU_THRESHOLDS[0]
        channels = [input_shape[f].channels for f in in_features]
        assert len(set(channels)) == 1, channels

        pooler, pooled_shape = _build_pooler(cfg, input_shape, cfg.MODEL.ROI_BOX_HEAD)
        heads, predictors, matchers = [], [], []
        for iou, weights in zip(cascade.IOUS, cascade.BBOX_REG_WEIGHTS):
            head = build_box_head(cfg, pooled_shape)
            heads.append(head)
            predictors.append(
                FastRCNNOutputLayers(
                    cfg, head.output_shape, box2box_transform=Box2BoxTransform(weights=weights)
                )
            )
            matchers.append(Matcher([iou], [0, 1], allow_low_quality_matches=False))
        return {
            "box_in_features": in_features,
            "box_pooler": pooler,
            "box_heads": heads,
            "box_predictors": predictors,
            "proposal_matchers": matchers,
        }

    def forward(self, images, features, proposals, targets=None):
        if self.training:
            proposals = self.label_and_sample_proposals(proposals, targets)
            losses = self._forward_box(features, proposals, targets)
            losses.update(self._forward_mask(features, proposals))
            losses.update(self._forward_keypoint(features, proposals))
            return proposals, losses
        pred_instances = self._forward_box(features, proposals)
        return self.forward_with_given_boxes(features, pred_instances), {}

    def _forward_box(self, features, proposals, targets=None):
        features = [features[f] for f in self.box_in_features]
        image_sizes = [x.image_size for x in proposals]
        outputs = []  # per stage (predictor, predictions, proposals)
        boxes = None
        for k, predictor in enumerate(self.box_predictor):
            if k > 0:
                # each stage refines the boxes the stage before it predicted
                proposals = self._create_proposals_from_boxes(boxes, image_sizes)
                if self.training:
                    proposals = self._match_and_label_boxes(proposals, k, targets)
            predictions = self._run_stage(features, proposals, k)
            boxes = predictor.predict_boxes(predictions, proposals)
            outputs.append((predictor, predictions, proposals))

        if self.training:
            losses = {}
            storage = get_event_storage()
            for k, (predictor, predictions, proposals) in enumerate(outputs):
                with storage.name_scope(f"stage{k}"):
                    stage_losses = predictor.losses(predictions, proposals)
                losses.update({f"{name}_stage{k}": v for name, v in stage_losses.items()})
            return losses

        # class scores are averaged over the stages, boxes come from the last one
        stage_scores = [p.predict_probs(preds, props) for p, preds, props in outputs]
        scores = [
            sum(per_image) * (1.0 / self.num_cascade_stages) for per_image in zip(*stage_scores)
        ]
        last = outputs[-1][0]
        pred_instances, _ = fast_rcnn_inference(
            boxes,
            scores,
            image_sizes,
            last.test_score_thresh,
            last.test_nms_thresh,
            last.test_topk_per_image,
        )
        return pred_instances

    @torch.no_grad()
    def _match_and_label_boxes(self, proposals, stage, targets):
        """Sets gt_classes and gt_boxes of the proposals from this stage's matcher."""
        num_fg = []
        for props, tgt in zip(proposals, targets):
            matched_idxs, labels = self.proposal_matchers[stage](
                pairwise_iou(tgt.gt_boxes, props.proposal_boxes)
            )
            if len(tgt) > 0:
                gt_classes = tgt.gt_classes[matched_idxs]
                gt_classes[labels == 0] = self.num_classes
                gt_boxes = tgt.gt_boxes[matched_idxs]
            else:
                gt_classes = torch.zeros_like(matched_idxs) + self.num_classes
                gt_boxes = Boxes(tgt.gt_boxes.tensor.new_zeros((len(props), 4)))
            props.gt_classes = gt_classes
            props.gt_boxes = gt_boxes
            num_fg.append((labels == 1).sum().item())

        storage = get_event_storage()
        total = sum(len(p) for p in proposals)
        storage.put_scalar(f"stage{stage}/roi_head/num_fg_samples", sum(num_fg) / len(num_fg))
        storage.put_scalar(
            f"stage{stage}/roi_head/num_bg_samples", (total - sum(num_fg)) / len(num_fg)
        )
        return proposals

    def _run_stage(self, features, proposals, stage):
        pooled = self.box_pooler(features, [x.proposal_boxes for x in proposals])
        if self.training:
            # so that the pooled features get an averaged, not a summed, gradient
            pooled = _ScaleGradient.apply(pooled, 1.0 / self.num_cascade_stages)
        return self.box_predictor[stage](self.box_head[stage](pooled))

    def _create_proposals_from_boxes(self, boxes, image_sizes):
        """boxes: per image an (Ri, 4) tensor; returns Instances with proposal_boxes."""
        proposals = []
        for tensor, size in zip(boxes, image_sizes):
            b = Boxes(tensor.detach())
            b.clip(size)
            if self.training:
                b = b[b.nonempty()]
            props = Instances(size)
            props.proposal_boxes = b
            proposals.append(props)
        return proposals
