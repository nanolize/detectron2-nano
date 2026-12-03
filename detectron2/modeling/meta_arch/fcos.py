from typing import List, Optional, Tuple
import torch
from fvcore.nn import sigmoid_focal_loss_jit
from torch import nn
from torch.nn import functional as F

from detectron2.layers.nms import batched_nms
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.structures.boxes import Boxes, pairwise_point_box_distance
from detectron2.structures.image_list import ImageList
from detectron2.structures.instances import Instances

from ..anchor_generator import DefaultAnchorGenerator
from ..backbone.backbone import Backbone
from ..box_regression import Box2BoxTransformLinear, _dense_box_regression_loss
from .dense_detector import DenseDetector
from .retinanet import RetinaNetHead

__all__ = ["FCOS"]


class FCOS(DenseDetector):
    def __init__(
        self,
        *,
        backbone: Backbone,
        head: nn.Module,
        head_in_features: Optional[List[str]] = None,
        box2box_transform=None,
        num_classes,
        center_sampling_radius: float = 1.5,
        focal_loss_alpha=0.25,
        focal_loss_gamma=2.0,
        test_score_thresh=0.2,
        test_topk_candidates=1000,
        test_nms_thresh=0.6,
        max_detections_per_image=100,
        pixel_mean,
        pixel_std,
    ):
        """
        center_sampling_radius: an anchor can match a box only when its center is within
            this many strides of the box center.
        """
        super().__init__(
            backbone, head, head_in_features, pixel_mean=pixel_mean, pixel_std=pixel_std
        )
        self.num_classes = num_classes
        # one square anchor per location, as large as the level's stride
        shapes = backbone.output_shape()
        strides = [shapes[f].stride for f in self.head_in_features]
        self.anchor_generator = DefaultAnchorGenerator(
            sizes=[[s] for s in strides], aspect_ratios=[1.0], strides=strides
        )
        if box2box_transform is None:
            box2box_transform = Box2BoxTransformLinear(normalize_by_size=True)
        self.box2box_transform = box2box_transform
        self.center_sampling_radius = float(center_sampling_radius)
        self.focal_loss_alpha = focal_loss_alpha
        self.focal_loss_gamma = focal_loss_gamma
        self.test_score_thresh = test_score_thresh
        self.test_topk_candidates = test_topk_candidates
        self.test_nms_thresh = test_nms_thresh
        self.max_detections_per_image = max_detections_per_image

    def forward_training(self, images, features, predictions, gt_instances):
        pred_logits, pred_anchor_deltas, pred_centerness = self._transpose_dense_predictions(
            predictions, [self.num_classes, 4, 1]
        )
        anchors = self.anchor_generator(features)
        gt_labels, gt_boxes = self.label_anchors(anchors, gt_instances)
        return self.losses(
            anchors, pred_logits, gt_labels, pred_anchor_deltas, gt_boxes, pred_centerness
        )

    @torch.no_grad()
    def _match_anchors(self, gt_boxes: Boxes, anchors: List[Boxes]):
        """
        Returns the (M, R) match quality of M boxes and R anchors: 0 where they do not
        match, else larger for smaller boxes.
        """
        first, last = len(anchors[0]), len(anchors[-1])
        anchors = Boxes.cat(anchors)
        centers = anchors.get_centers()
        sizes = anchors.tensor[:, 2] - anchors.tensor[:, 0]

        # each level takes the boxes of a range of sizes, open at both ends of the pyramid
        lower = sizes * 4
        lower[:first] = 0
        upper = sizes * 8
        upper[-last:] = float("inf")

        # the anchor center lies near the box center ...
        offsets = (centers[None, :, :] - gt_boxes.get_centers()[:, None, :]).abs_()
        quality = offsets.max(dim=2).values < self.center_sampling_radius * sizes[None, :]
        # ... and inside the box ...
        dist = pairwise_point_box_distance(centers, gt_boxes).permute(1, 0, 2)  # (M, R, 4)
        quality &= dist.min(dim=2).values > 0
        # ... and its largest distance to the box edges is in the range of its level
        dist = dist.max(dim=2).values
        quality &= (dist > lower[None, :]) & (dist < upper[None, :])

        quality = quality.to(torch.float32)
        quality *= 1e8 - gt_boxes.area()[:, None]
        return quality

    @torch.no_grad()
    def label_anchors(self, anchors: List[Boxes], gt_instances: List[Instances]):
        """Same return value as RetinaNet.label_anchors, without ignored anchors."""
        gt_labels, matched_gt_boxes = [], []
        for inst in gt_instances:
            if len(inst) > 0:
                quality, matched_idxs = self._match_anchors(inst.gt_boxes, anchors).max(dim=0)
                matched_idxs[quality < 1e-5] = -1
                clipped = matched_idxs.clip(min=0)
                boxes = inst.gt_boxes.tensor[clipped]
                labels = inst.gt_classes[clipped]
                labels[matched_idxs < 0] = self.num_classes
            else:
                boxes = torch.zeros_like(Boxes.cat(anchors).tensor)
                labels = torch.full(
                    (len(boxes),),
                    fill_value=self.num_classes,
                    dtype=torch.long,
                    device=boxes.device,
                )
            gt_labels.append(labels)
            matched_gt_boxes.append(boxes)
        return gt_labels, matched_gt_boxes

    def losses(
        self, anchors, pred_logits, gt_labels, pred_anchor_deltas, gt_boxes, pred_centerness
    ):
        """As RetinaNet.losses, with the per-level (N, Hi*Wi*A, 1) centerness logits."""
        gt_labels = torch.stack(gt_labels)
        positive = (gt_labels >= 0) & (gt_labels != self.num_classes)
        normalizer = self._loss_normalizer(positive, 300)

        # the background class, the last one, has no logit
        target = F.one_hot(gt_labels, num_classes=self.num_classes + 1)[:, :, :-1]
        loss_cls = sigmoid_focal_loss_jit(
            torch.cat(pred_logits, dim=1),
            target.to(pred_logits[0].dtype),
            alpha=self.focal_loss_alpha,
            gamma=self.focal_loss_gamma,
            reduction="sum",
        )
        loss_box_reg = _dense_box_regression_loss(
            anchors,
            self.box2box_transform,
            pred_anchor_deltas,
            gt_boxes,
            positive,
            box_reg_loss_type="giou",
        )
        ctrness = torch.cat(pred_centerness, dim=1).squeeze(dim=2)
        loss_ctr = F.binary_cross_entropy_with_logits(
            ctrness[positive],
            self.compute_ctrness_targets(anchors, gt_boxes)[positive],
            reduction="sum",
        )
        return {
            "loss_fcos_cls": loss_cls / normalizer,
            "loss_fcos_loc": loss_box_reg / normalizer,
            "loss_fcos_ctr": loss_ctr / normalizer,
        }

    def compute_ctrness_targets(self, anchors: List[Boxes], gt_boxes: List[torch.Tensor]):
        """Returns the (N, R) centerness of each anchor in the gt box matched to it."""
        anchors = Boxes.cat(anchors).tensor
        deltas = torch.stack(
            [self.box2box_transform.get_deltas(anchors, boxes) for boxes in gt_boxes], dim=0
        )
        if len(deltas) == 0:
            return deltas.new_zeros(len(deltas))
        left_right = deltas[:, :, [0, 2]]
        top_bottom = deltas[:, :, [1, 3]]
        ctrness = (left_right.min(dim=-1)[0] / left_right.max(dim=-1)[0]) * (
            top_bottom.min(dim=-1)[0] / top_bottom.max(dim=-1)[0]
        )
        return torch.sqrt(ctrness)

    def forward_inference(
        self,
        images: ImageList,
        features: List[torch.Tensor],
        predictions: List[List[torch.Tensor]],
    ):
        pred_logits, pred_anchor_deltas, pred_centerness = self._transpose_dense_predictions(
            predictions, [self.num_classes, 4, 1]
        )
        anchors = self.anchor_generator(features)

        results: List[Instances] = []
        for i, image_size in enumerate(images.image_sizes):
            # the score is the geometric mean of class probability and centerness
            scores = [
                torch.sqrt(cls[i].sigmoid_() * ctr[i].sigmoid_())
                for cls, ctr in zip(pred_logits, pred_centerness)
            ]
            deltas = [x[i] for x in pred_anchor_deltas]
            results.append(self.inference_single_image(anchors, scores, deltas, image_size))
        return results


    def inference_single_image(
        self,
        anchors: List[Boxes],
        box_cls: List[torch.Tensor],
        box_delta: List[torch.Tensor],
        image_size: Tuple[int, int],
    ):
        """As RetinaNet.inference_single_image."""
        pred = self._decode_multi_level_predictions(
            anchors,
            box_cls,
            box_delta,
            self.test_score_thresh,
            self.test_topk_candidates,
            image_size,
        )
        keep = batched_nms(
            pred.pred_boxes.tensor, pred.scores, pred.pred_classes, self.test_nms_thresh
        )
        return pred[keep[: self.max_detections_per_image]]


class FCOSHead(RetinaNetHead):
    """A RetinaNetHead with one anchor per location and a centerness output on the box tower."""

    def __init__(self, *, input_shape: List[ShapeSpec], conv_dims: List[int], **kwargs):
        super().__init__(input_shape=input_shape, conv_dims=conv_dims, num_anchors=1, **kwargs)
        self._num_features = len(input_shape)
        self.ctrness = nn.Conv2d(conv_dims[-1], 1, kernel_size=3, stride=1, padding=1)
        torch.nn.init.normal_(self.ctrness.weight, std=0.01)
        torch.nn.init.constant_(self.ctrness.bias, 0)

    def forward(self, features):
        assert len(features) == self._num_features
        logits = []
        bbox_reg = []
        ctrness = []
        for x in features:
            logits.append(self.cls_score(self.cls_subnet(x)))
            tower = self.bbox_subnet(x)
            bbox_reg.append(self.bbox_pred(tower))
            ctrness.append(self.ctrness(tower))
        return logits, bbox_reg, ctrness
