import torch

from detectron2.config.config import configurable
from detectron2.layers.nms import batched_nms_rotated
from detectron2.structures.instances import Instances
from detectron2.structures.rotated_boxes import RotatedBoxes, pairwise_iou

from ..box_regression import Box2BoxTransformRotated
from .fast_rcnn import FastRCNNOutputLayers
from .roi_heads import ROI_HEADS_REGISTRY, StandardROIHeads, _box_head_args

# Shapes as in fast_rcnn.py, with 5-d (x, y, w, h, angle) boxes and deltas.


def fast_rcnn_inference_rotated(
    boxes, scores, image_shapes, score_thresh, nms_thresh, topk_per_image
):
    """fast_rcnn_inference for rotated boxes: per image (Ri, K*5) or (Ri, 5) boxes."""
    per_image = [
        fast_rcnn_inference_single_image_rotated(
            b, s, shape, score_thresh, nms_thresh, topk_per_image
        )
        for s, b, shape in zip(scores, boxes, image_shapes)
    ]
    return [r[0] for r in per_image], [r[1] for r in per_image]


@torch.no_grad()
def fast_rcnn_inference_single_image_rotated(
    boxes, scores, image_shape, score_thresh, nms_thresh, topk_per_image
):
    finite = torch.isfinite(boxes).all(dim=1) & torch.isfinite(scores).all(dim=1)
    if not finite.all():
        boxes = boxes[finite]
        scores = scores[finite]

    scores = scores[:, :-1]
    reg_classes = boxes.shape[1] // 5
    clipped = RotatedBoxes(boxes.reshape(-1, 5))
    clipped.clip(image_shape)
    boxes = clipped.tensor.view(-1, reg_classes, 5)

    # (region index, class index) of every score above the threshold
    above = scores > score_thresh
    picked = above.nonzero()
    boxes = boxes[picked[:, 0], 0] if reg_classes == 1 else boxes[above]
    scores = scores[above]

    keep = batched_nms_rotated(boxes, scores, picked[:, 1], nms_thresh)
    if topk_per_image >= 0:
        keep = keep[:topk_per_image]
    picked = picked[keep]

    result = Instances(image_shape)
    result.pred_boxes = RotatedBoxes(boxes[keep])
    result.scores = scores[keep]
    result.pred_classes = picked[:, 1]
    return result, picked[:, 0]


class RotatedFastRCNNOutputLayers(FastRCNNOutputLayers):
    @classmethod
    def from_config(cls, cfg, input_shape):
        args = super().from_config(cfg, input_shape)
        args["box2box_transform"] = Box2BoxTransformRotated(
            weights=cfg.MODEL.ROI_BOX_HEAD.BBOX_REG_WEIGHTS
        )
        return args

    def inference(self, predictions, proposals):
        return fast_rcnn_inference_rotated(
            self.predict_boxes(predictions, proposals),
            self.predict_probs(predictions, proposals),
            [p.image_size for p in proposals],
            self.test_score_thresh,
            self.test_nms_thresh,
            self.test_topk_per_image,
        )


@ROI_HEADS_REGISTRY.register()
class RROIHeads(StandardROIHeads):
    @configurable
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        assert (
            not self.mask_on and not self.keypoint_on
        ), "Mask/Keypoints not supported in Rotated ROIHeads."
        assert not self.train_on_pred_boxes, "train_on_pred_boxes not implemented for RROIHeads!"

    @classmethod
    def _init_box_head(cls, cfg, input_shape):
        pooler_type = cfg.MODEL.ROI_BOX_HEAD.POOLER_TYPE
        assert pooler_type in ["ROIAlignRotated"], pooler_type
        return _box_head_args(cfg, input_shape, RotatedFastRCNNOutputLayers)

    @torch.no_grad()
    def label_and_sample_proposals(self, proposals, targets):
        """As in ROIHeads with rotated IoU; of the gt fields only gt_boxes is copied."""
        return self._label_and_sample(proposals, targets, pairwise_iou, ("gt_boxes",))
