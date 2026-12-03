from typing import Callable, Dict, List, Optional, Tuple, Union
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config.config import configurable
from detectron2.data.detection_utils import get_fed_loss_cls_weights
from detectron2.layers.nms import batched_nms
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.layers.wrappers import cat, cross_entropy, nonzero_tuple
from detectron2.modeling.box_regression import Box2BoxTransform, _dense_box_regression_loss
from detectron2.structures.boxes import Boxes
from detectron2.structures.instances import Instances
from detectron2.utils.events import get_event_storage

__all__ = ["fast_rcnn_inference", "FastRCNNOutputLayers"]

# Shapes in this module: R regions over all images, Ri of image i, K foreground classes;
# class index K is the background.


def fast_rcnn_inference(
    boxes: List[torch.Tensor],
    scores: List[torch.Tensor],
    image_shapes: List[Tuple[int, int]],
    score_thresh: float,
    nms_thresh: float,
    topk_per_image: int,
):
    """
    boxes: per image (Ri, K*4), or (Ri, 4) when class-agnostic; scores: per image (Ri, K+1).
    Returns the per-image Instances and, per image, the indices in [0, Ri) of the kept regions.
    """
    per_image = [
        fast_rcnn_inference_single_image(b, s, shape, score_thresh, nms_thresh, topk_per_image)
        for s, b, shape in zip(scores, boxes, image_shapes)
    ]
    return [r[0] for r in per_image], [r[1] for r in per_image]


def _log_classification_stats(pred_logits, gt_classes, prefix="fast_rcnn"):
    total = gt_classes.numel()
    if total == 0:
        return
    pred = pred_logits.argmax(dim=1)
    bg = pred_logits.shape[1] - 1
    fg = (gt_classes >= 0) & (gt_classes < bg)
    num_fg = int(fg.sum())
    storage = get_event_storage()
    storage.put_scalar(f"{prefix}/cls_accuracy", int((pred == gt_classes).sum()) / total)
    if num_fg > 0:
        fg_pred = pred[fg]
        storage.put_scalar(
            f"{prefix}/fg_cls_accuracy", int((fg_pred == gt_classes[fg]).sum()) / num_fg
        )
        storage.put_scalar(f"{prefix}/false_negative", int((fg_pred == bg).sum()) / num_fg)


def fast_rcnn_inference_single_image(
    boxes,
    scores,
    image_shape: Tuple[int, int],
    score_thresh: float,
    nms_thresh: float,
    topk_per_image: int,
):
    finite = torch.isfinite(boxes).all(dim=1) & torch.isfinite(scores).all(dim=1)
    if not finite.all():
        boxes = boxes[finite]
        scores = scores[finite]

    scores = scores[:, :-1]
    reg_classes = boxes.shape[1] // 4
    clipped = Boxes(boxes.reshape(-1, 4))
    clipped.clip(image_shape)
    boxes = clipped.tensor.view(-1, reg_classes, 4)

    # (region index, class index) of every score above the threshold
    above = scores > score_thresh
    picked = above.nonzero()
    if reg_classes == 1:
        boxes = boxes[picked[:, 0], 0]
    else:
        boxes = boxes[above]
    scores = scores[above]

    keep = batched_nms(boxes, scores, picked[:, 1], nms_thresh)
    if topk_per_image >= 0:
        keep = keep[:topk_per_image]
    picked = picked[keep]

    result = Instances(image_shape)
    result.pred_boxes = Boxes(boxes[keep])
    result.scores = scores[keep]
    result.pred_classes = picked[:, 1]
    return result, picked[:, 0]


class FastRCNNOutputLayers(nn.Module):
    @configurable
    def __init__(
        self,
        input_shape: ShapeSpec,
        *,
        box2box_transform,
        num_classes: int,
        test_score_thresh: float = 0.0,
        test_nms_thresh: float = 0.5,
        test_topk_per_image: int = 100,
        cls_agnostic_bbox_reg: bool = False,
        smooth_l1_beta: float = 0.0,
        box_reg_loss_type: str = "smooth_l1",
        loss_weight: Union[float, Dict[str, float]] = 1.0,
        use_fed_loss: bool = False,
        use_sigmoid_ce: bool = False,
        get_fed_loss_cls_weights: Optional[Callable] = None,
        fed_loss_num_classes: int = 50,
    ):
        """
        loss_weight: one float for both losses or a dict keyed loss_cls / loss_box_reg.
        get_fed_loss_cls_weights: called without arguments for the (num_classes,) weights of
            the federated loss.
        """
        super().__init__()
        if isinstance(input_shape, int):
            input_shape = ShapeSpec(channels=input_shape)
        self.num_classes = num_classes
        in_dim = input_shape.channels * (input_shape.width or 1) * (input_shape.height or 1)
        self.cls_score = nn.Linear(in_dim, num_classes + 1)
        reg_classes = 1 if cls_agnostic_bbox_reg else num_classes
        self.bbox_pred = nn.Linear(in_dim, reg_classes * len(box2box_transform.weights))

        nn.init.normal_(self.cls_score.weight, std=0.01)
        nn.init.normal_(self.bbox_pred.weight, std=0.001)
        nn.init.constant_(self.cls_score.bias, 0)
        nn.init.constant_(self.bbox_pred.bias, 0)

        self.box2box_transform = box2box_transform
        self.smooth_l1_beta = smooth_l1_beta
        self.test_score_thresh = test_score_thresh
        self.test_nms_thresh = test_nms_thresh
        self.test_topk_per_image = test_topk_per_image
        self.box_reg_loss_type = box_reg_loss_type
        if isinstance(loss_weight, float):
            loss_weight = {"loss_cls": loss_weight, "loss_box_reg": loss_weight}
        self.loss_weight = loss_weight
        self.use_fed_loss = use_fed_loss
        self.use_sigmoid_ce = use_sigmoid_ce
        self.fed_loss_num_classes = fed_loss_num_classes

        if use_fed_loss:
            assert use_sigmoid_ce, "Please use sigmoid cross entropy loss with federated loss"
            weights = get_fed_loss_cls_weights()
            assert (
                len(weights) == num_classes
            ), "Please check the provided fed_loss_cls_weights. Their size should match num_classes"
            self.register_buffer("fed_loss_cls_weights", weights)

    @classmethod
    def from_config(cls, cfg, input_shape):
        head = cfg.MODEL.ROI_BOX_HEAD
        return {
            "input_shape": input_shape,
            "box2box_transform": Box2BoxTransform(weights=head.BBOX_REG_WEIGHTS),
            "num_classes": cfg.MODEL.ROI_HEADS.NUM_CLASSES,
            "cls_agnostic_bbox_reg": head.CLS_AGNOSTIC_BBOX_REG,
            "smooth_l1_beta": head.SMOOTH_L1_BETA,
            "test_score_thresh": cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST,
            "test_nms_thresh": cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST,
            "test_topk_per_image": cfg.TEST.DETECTIONS_PER_IMAGE,
            "box_reg_loss_type": head.BBOX_REG_LOSS_TYPE,
            "loss_weight": {"loss_box_reg": head.BBOX_REG_LOSS_WEIGHT},
            "use_fed_loss": head.USE_FED_LOSS,
            "use_sigmoid_ce": head.USE_SIGMOID_CE,
            "get_fed_loss_cls_weights": lambda: get_fed_loss_cls_weights(
                dataset_names=cfg.DATASETS.TRAIN, freq_weight_power=head.FED_LOSS_FREQ_WEIGHT_POWER
            ),
            "fed_loss_num_classes": head.FED_LOSS_NUM_CLASSES,
        }

    def forward(self, x):
        """Returns (R, K+1) class scores and (R, K*B) or (R, B) box deltas."""
        if x.dim() > 2:
            x = torch.flatten(x, start_dim=1)
        return self.cls_score(x), self.bbox_pred(x)

    def losses(self, predictions, proposals):
        """proposals carry proposal_boxes, gt_classes and, unless all are negative, gt_boxes."""
        scores, deltas = predictions
        if len(proposals):
            gt_classes = cat([p.gt_classes for p in proposals], dim=0)
            proposal_boxes = cat([p.proposal_boxes.tensor for p in proposals], dim=0)
            assert not proposal_boxes.requires_grad, "Proposals should not require gradients!"
            # without gt_boxes nothing is foreground, so any box of the right shape will do
            gt_boxes = cat(
                [(p.gt_boxes if p.has("gt_boxes") else p.proposal_boxes).tensor for p in proposals],
                dim=0,
            )
        else:
            gt_classes = torch.empty(0)
            proposal_boxes = gt_boxes = torch.empty((0, 4), device=deltas.device)
        _log_classification_stats(scores, gt_classes)

        if self.use_sigmoid_ce:
            loss_cls = self.sigmoid_cross_entropy_loss(scores, gt_classes)
        else:
            loss_cls = cross_entropy(scores, gt_classes, reduction="mean")
        losses = {
            "loss_cls": loss_cls,
            "loss_box_reg": self.box_reg_loss(proposal_boxes, gt_boxes, deltas, gt_classes),
        }
        return {k: v * self.loss_weight.get(k, 1.0) for k, v in losses.items()}

    def get_fed_loss_classes(self, gt_classes, num_fed_loss_classes, num_classes, weight):
        """The classes present in gt_classes, filled up to num_fed_loss_classes with
        negatives sampled in proportion to weight."""
        present = torch.unique(gt_classes)
        if len(present) >= num_fed_loss_classes:
            return present
        prob = present.new_ones(num_classes + 1).float()
        prob[-1] = 0
        prob[:num_classes] = weight.float().clone()
        prob[present] = 0
        sampled = torch.multinomial(prob, num_fed_loss_classes - len(present), replacement=False)
        return torch.cat([present, sampled])

    def sigmoid_cross_entropy_loss(self, pred_class_logits, gt_classes):
        if pred_class_logits.numel() == 0:
            return pred_class_logits.new_zeros([1])[0]
        N, K = pred_class_logits.shape[0], pred_class_logits.shape[1] - 1
        # one-hot over K+1 classes, of which the background column is dropped
        target = pred_class_logits.new_zeros(N, K + 1)
        target[torch.arange(len(gt_classes), device=gt_classes.device), gt_classes] = 1
        target = target[:, :K]
        loss = F.binary_cross_entropy_with_logits(
            pred_class_logits[:, :-1], target, reduction="none"
        )
        if self.use_fed_loss:
            chosen = self.get_fed_loss_classes(
                gt_classes,
                num_fed_loss_classes=self.fed_loss_num_classes,
                num_classes=K,
                weight=self.fed_loss_cls_weights,
            )
            mask = chosen.new_zeros(K + 1)
            mask[chosen] = 1
            loss = loss * mask[:K].float()
        return torch.sum(loss) / N

    def box_reg_loss(self, proposal_boxes, gt_boxes, pred_deltas, gt_classes):
        """proposal_boxes, gt_boxes: (R, 4 or 5); pred_deltas: as returned by forward()."""
        box_dim = proposal_boxes.shape[1]
        fg = nonzero_tuple((gt_classes >= 0) & (gt_classes < self.num_classes))[0]
        if pred_deltas.shape[1] == box_dim:
            fg_deltas = pred_deltas[fg]
        else:
            fg_deltas = pred_deltas.view(-1, self.num_classes, box_dim)[fg, gt_classes[fg]]
        loss = _dense_box_regression_loss(
            [proposal_boxes[fg]],
            self.box2box_transform,
            [fg_deltas.unsqueeze(0)],
            [gt_boxes[fg]],
            ...,
            self.box_reg_loss_type,
            self.smooth_l1_beta,
        )
        # Divided by all regions, not the foreground ones, so that every foreground
        # region weighs the same whatever its batch holds.
        return loss / max(gt_classes.numel(), 1.0)

    def inference(self, predictions: Tuple[torch.Tensor, torch.Tensor], proposals: List[Instances]):
        return fast_rcnn_inference(
            self.predict_boxes(predictions, proposals),
            self.predict_probs(predictions, proposals),
            [p.image_size for p in proposals],
            self.test_score_thresh,
            self.test_nms_thresh,
            self.test_topk_per_image,
        )

    def predict_boxes_for_gt_classes(self, predictions, proposals):
        """Per image the (Ri, B) boxes predicted for each proposal's gt class."""
        if not len(proposals):
            return []
        _, deltas = predictions
        proposal_boxes = cat([p.proposal_boxes.tensor for p in proposals], dim=0)
        N, B = proposal_boxes.shape
        boxes = self.box2box_transform.apply_deltas(deltas, proposal_boxes)
        K = boxes.shape[1] // B
        if K > 1:
            # ignored and background proposals have no usable class index
            gt_classes = torch.cat([p.gt_classes for p in proposals], dim=0).clamp_(0, K - 1)
            boxes = boxes.view(N, K, B)[
                torch.arange(N, dtype=torch.long, device=boxes.device), gt_classes
            ]
        return boxes.split([len(p) for p in proposals])

    def predict_boxes(
        self, predictions: Tuple[torch.Tensor, torch.Tensor], proposals: List[Instances]
    ):
        """Per image the (Ri, K*B) boxes of all classes, or (Ri, B) when class-agnostic."""
        if not len(proposals):
            return []
        proposal_boxes = cat([p.proposal_boxes.tensor for p in proposals], dim=0)
        boxes = self.box2box_transform.apply_deltas(predictions[1], proposal_boxes)
        return boxes.split([len(p) for p in proposals])

    def predict_probs(
        self, predictions: Tuple[torch.Tensor, torch.Tensor], proposals: List[Instances]
    ):
        """Per image the (Ri, K+1) class probabilities."""
        scores = predictions[0]
        probs = scores.sigmoid() if self.use_sigmoid_ce else F.softmax(scores, dim=-1)
        return probs.split([len(p) for p in proposals], dim=0)
