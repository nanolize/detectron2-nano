import numpy as np
from typing import Dict, List, Optional, Tuple
import torch
from torch import Tensor, nn

from detectron2.data.detection_utils import convert_image_to_rgb
from detectron2.layers.wrappers import move_device_like
from detectron2.structures.boxes import Boxes
from detectron2.structures.image_list import ImageList
from detectron2.structures.instances import Instances
from detectron2.utils.events import get_event_storage

from ..backbone.backbone import Backbone
from ..postprocessing import detector_postprocess
from .rcnn import GeneralizedRCNN


def permute_to_N_HWA_K(tensor, K: int):
    """(N, Ai*K, H, W) -> (N, H*W*Ai, K)"""
    assert tensor.dim() == 4, tensor.shape
    N, _, H, W = tensor.shape
    return tensor.view(N, -1, K, H, W).permute(0, 3, 4, 1, 2).reshape(N, -1, K)


class DenseDetector(nn.Module):
    """
    A backbone and a head that predicts for every anchor of every feature level.
    Subclasses provide forward_training and forward_inference, and box2box_transform for
    the decoding helpers.
    """

    def __init__(
        self,
        backbone: Backbone,
        head: nn.Module,
        head_in_features: Optional[List[str]] = None,
        *,
        pixel_mean,
        pixel_std,
    ):
        """head_in_features: None takes all backbone outputs, from high to low resolution."""
        super().__init__()
        self.backbone = backbone
        self.head = head
        if head_in_features is None:
            shapes = backbone.output_shape()
            head_in_features = sorted(shapes.keys(), key=lambda name: shapes[name].stride)
        self.head_in_features = head_in_features
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)

    @property
    def device(self):
        return self.pixel_mean.device

    def _move_to_current_device(self, x):
        return move_device_like(x, self.pixel_mean)

    def forward(self, batched_inputs: List[Dict[str, Tensor]]):
        """Inputs and outputs as in GeneralizedRCNN.forward."""
        images = self.preprocess_image(batched_inputs)
        features = self.backbone(images.tensor)
        features = [features[f] for f in self.head_in_features]
        predictions = self.head(features)

        if self.training:
            assert not torch.jit.is_scripting(), "Not supported"
            assert "instances" in batched_inputs[0], "Instance annotations are missing in training!"
            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
            return self.forward_training(images, features, predictions, gt_instances)
        else:
            results = self.forward_inference(images, features, predictions)
            if torch.jit.is_scripting():
                return results
            return GeneralizedRCNN._postprocess(results, batched_inputs, images.image_sizes)

    def forward_training(self, images, features, predictions, gt_instances):
        raise NotImplementedError()

    def preprocess_image(self, batched_inputs: List[Dict[str, Tensor]]):
        normalized = [
            (self._move_to_current_device(x["image"]) - self.pixel_mean) / self.pixel_std
            for x in batched_inputs
        ]
        return ImageList.from_tensors(
            normalized,
            self.backbone.size_divisibility,
            padding_constraints=self.backbone.padding_constraints,
        )

    def _transpose_dense_predictions(
        self, predictions: List[List[Tensor]], dims_per_anchor: List[int]
    ) -> List[List[Tensor]]:
        """
        predictions: per head output, per level (N, Ai*K, Hi, Wi), with K the entry of
        dims_per_anchor for that output. Returns them as (N, Hi*Wi*Ai, K).
        """
        assert len(predictions) == len(dims_per_anchor)
        res: List[List[Tensor]] = []
        for pred, K in zip(predictions, dims_per_anchor):
            res.append([permute_to_N_HWA_K(x, K) for x in pred])
        return res

    def _ema_update(self, name: str, value: float, initial_value: float, momentum: float = 0.9):
        old = getattr(self, name) if hasattr(self, name) else initial_value
        new = old * momentum + value * (1 - momentum)
        setattr(self, name, new)
        return new

    def _loss_normalizer(self, pos_mask, initial_value: float):
        """Logs the positive anchors per image of an (N, R) mask and returns their running count."""
        num_pos = pos_mask.sum().item()
        get_event_storage().put_scalar("num_pos_anchors", num_pos / len(pos_mask))
        return self._ema_update("loss_normalizer", max(num_pos, 1), initial_value)

    def _decode_per_level_predictions(
        self,
        anchors: Boxes,
        pred_scores: Tensor,
        pred_deltas: Tensor,
        score_thresh: float,
        topk_candidates: int,
        image_size: Tuple[int, int],
    ) -> Instances:
        """
        pred_scores: (Hi*Wi*A, K); pred_deltas: (Hi*Wi*A, 4). Returns the boxes of the
        topk_candidates best (anchor, class) pairs scoring above score_thresh.
        """
        above = pred_scores > score_thresh
        pred_scores = pred_scores[above]
        pairs = torch.nonzero(above)  # (anchor index, class index)

        count = pairs.shape[0]
        if isinstance(count, Tensor):  # while tracing
            k = torch.clamp(count, max=topk_candidates)
        else:
            k = min(count, topk_candidates)
        pred_scores, order = pred_scores.topk(k)
        anchor_idxs, class_idxs = pairs[order].unbind(dim=1)

        boxes = self.box2box_transform.apply_deltas(
            pred_deltas[anchor_idxs], anchors.tensor[anchor_idxs]
        )
        return Instances(
            image_size, pred_boxes=Boxes(boxes), scores=pred_scores, pred_classes=class_idxs
        )

    def _decode_multi_level_predictions(
        self,
        anchors: List[Boxes],
        pred_scores: List[Tensor],
        pred_deltas: List[Tensor],
        score_thresh: float,
        topk_candidates: int,
        image_size: Tuple[int, int],
    ) -> Instances:
        per_level = [
            self._decode_per_level_predictions(
                a, scores, deltas, score_thresh, topk_candidates, image_size
            )
            for scores, deltas, a in zip(pred_scores, pred_deltas, anchors)
        ]
        # called on an instance because TorchScript cannot compile Instances.cat
        return per_level[0].cat(per_level)

    def visualize_training(self, batched_inputs, results):
        from detectron2.utils.visualizer import Visualizer

        assert len(batched_inputs) == len(
            results
        ), "Cannot visualize inputs and results of different sizes"
        max_boxes = 20
        inp = batched_inputs[0]
        img = convert_image_to_rgb(inp["image"].permute(1, 2, 0), self.input_format)
        gt_img = Visualizer(img, None).overlay_instances(boxes=inp["instances"].gt_boxes)
        result = detector_postprocess(results[0], img.shape[0], img.shape[1])
        boxes = result.pred_boxes.tensor.detach().cpu().numpy()[0:max_boxes]
        pred_img = Visualizer(img, None).overlay_instances(boxes=boxes)
        both = np.vstack((gt_img.get_image(), pred_img.get_image()))
        get_event_storage().put_image(
            f"Top: GT bounding boxes; Bottom: {max_boxes} Highest Scoring Results",
            both.transpose(2, 0, 1),
        )
