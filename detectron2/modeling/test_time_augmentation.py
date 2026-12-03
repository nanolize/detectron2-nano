import copy
import numpy as np
from contextlib import contextmanager
from typing import List
import torch
from fvcore.transforms import HFlipTransform, NoOpTransform
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from detectron2.config.config import configurable
from detectron2.data.detection_utils import read_image
from detectron2.data.transforms.augmentation import apply_augmentations
from detectron2.data.transforms.augmentation_impl import RandomFlip, ResizeShortestEdge
from detectron2.data.transforms.transform import ResizeTransform
from detectron2.structures.boxes import Boxes
from detectron2.structures.instances import Instances

from .meta_arch.rcnn import GeneralizedRCNN
from .postprocessing import detector_postprocess
from .roi_heads.fast_rcnn import fast_rcnn_inference_single_image

__all__ = ["DatasetMapperTTA", "GeneralizedRCNNWithTTA"]


def _to_chw_tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


class DatasetMapperTTA:
    """
    Maps a dataset dict with a CHW "image" tensor to one dict per augmentation: each
    min size, and its horizontal flip when flip is set. Every dict has the augmented
    "image" and under "transforms" the TransformList from the original image to it.
    """

    @configurable
    def __init__(self, min_sizes: List[int], max_size: int, flip: bool):
        self.min_sizes = min_sizes
        self.max_size = max_size
        self.flip = flip

    @classmethod
    def from_config(cls, cfg):
        aug = cfg.TEST.AUG
        return {"min_sizes": aug.MIN_SIZES, "max_size": aug.MAX_SIZE, "flip": aug.FLIP}

    def __call__(self, dataset_dict):
        image = dataset_dict["image"].permute(1, 2, 0).numpy()
        h, w = image.shape[:2]
        orig_shape = (dataset_dict["height"], dataset_dict["width"])
        # the image may already be a resized version of the original
        if (h, w) != orig_shape:
            pre_tfm = ResizeTransform(orig_shape[0], orig_shape[1], h, w)
        else:
            pre_tfm = NoOpTransform()

        candidates = []
        for min_size in self.min_sizes:
            resize = ResizeShortestEdge(min_size, self.max_size)
            candidates.append([resize])
            if self.flip:
                candidates.append([resize, RandomFlip(prob=1.0)])

        ret = []
        for augs in candidates:
            new_image, tfms = apply_augmentations(augs, np.copy(image))
            dic = copy.deepcopy(dataset_dict)
            dic["transforms"] = pre_tfm + tfms
            dic["image"] = _to_chw_tensor(new_image)
            ret.append(dic)
        return ret


class GeneralizedRCNNWithTTA(nn.Module):
    """Merges the boxes detected on every augmentation of an image and averages their masks."""

    def __init__(self, cfg, model, tta_mapper=None, batch_size=3):
        """batch_size: number of augmented images sent to the model at once."""
        super().__init__()
        if isinstance(model, DistributedDataParallel):
            model = model.module
        assert isinstance(
            model, GeneralizedRCNN
        ), "TTA is only supported on GeneralizedRCNN. Got a model of type {}".format(type(model))
        self.cfg = cfg.clone()
        assert not self.cfg.MODEL.KEYPOINT_ON, "TTA for keypoint is not supported yet"
        assert (
            not self.cfg.MODEL.LOAD_PROPOSALS
        ), "TTA for pre-computed proposals is not supported yet"

        self.model = model
        if tta_mapper is None:
            tta_mapper = DatasetMapperTTA(cfg)
        self.tta_mapper = tta_mapper
        self.batch_size = batch_size

    @contextmanager
    def _turn_off_roi_heads(self, attrs):
        """Sets those of the named attributes that the ROI heads have to False meanwhile."""
        roi_heads = self.model.roi_heads
        old = {a: getattr(roi_heads, a) for a in attrs if hasattr(roi_heads, a)}
        for a in old:
            setattr(roi_heads, a, False)
        yield
        for a, value in old.items():
            setattr(roi_heads, a, value)

    def _batch_inference(self, batched_inputs, detected_instances=None):
        if detected_instances is None:
            detected_instances = [None] * len(batched_inputs)
        outputs = []
        for start in range(0, len(batched_inputs), self.batch_size):
            end = start + self.batch_size
            instances = detected_instances[start:end]
            outputs.extend(
                self.model.inference(
                    batched_inputs[start:end],
                    instances if instances[0] is not None else None,
                    do_postprocess=False,
                )
            )
        return outputs

    def __call__(self, batched_inputs):
        """Inputs and outputs as in GeneralizedRCNN.forward; "file_name" can stand for "image"."""

        def with_image(dataset_dict):
            ret = copy.copy(dataset_dict)
            if "image" not in ret:
                ret["image"] = _to_chw_tensor(
                    read_image(ret.pop("file_name"), self.model.input_format)
                )
            if "height" not in ret and "width" not in ret:
                ret["height"], ret["width"] = ret["image"].shape[1:3]
            return ret

        return [self._inference_one_image(with_image(x)) for x in batched_inputs]

    def _inference_one_image(self, input):
        orig_shape = (input["height"], input["width"])
        augmented_inputs, tfms = self._get_augmented_inputs(input)
        with self._turn_off_roi_heads(["mask_on", "keypoint_on"]):
            all_boxes, all_scores, all_classes = self._get_augmented_boxes(augmented_inputs, tfms)
        merged = self._merge_detections(all_boxes, all_scores, all_classes, orig_shape)

        if self.cfg.MODEL.MASK_ON:
            augmented_instances = self._rescale_detected_boxes(augmented_inputs, merged, tfms)
            outputs = self._batch_inference(augmented_inputs, augmented_instances)
            del augmented_inputs, augmented_instances
            merged.pred_masks = self._reduce_pred_masks(outputs, tfms)
            merged = detector_postprocess(merged, *orig_shape)
        return {"instances": merged}

    def _get_augmented_inputs(self, input):
        augmented_inputs = self.tta_mapper(input)
        tfms = [x.pop("transforms") for x in augmented_inputs]
        return augmented_inputs, tfms

    def _get_augmented_boxes(self, augmented_inputs, tfms):
        """
        Returns the boxes detected on all augmentations, in the coordinates of the original
        image, as one (R, 4) tensor, with the lists of their R scores and R classes.
        """
        all_boxes = []
        all_scores = []
        all_classes = []
        for output, tfm in zip(self._batch_inference(augmented_inputs), tfms):
            boxes = output.pred_boxes.tensor
            original = tfm.inverse().apply_box(boxes.cpu().numpy())
            all_boxes.append(torch.from_numpy(original).to(boxes.device))
            all_scores.extend(output.scores)
            all_classes.extend(output.pred_classes)
        return torch.cat(all_boxes, dim=0), all_scores, all_classes

    def _merge_detections(self, all_boxes, all_scores, all_classes, shape_hw):
        num_classes = self.cfg.MODEL.ROI_HEADS.NUM_CLASSES
        # (R, K+1) scores, as fast_rcnn_inference_single_image takes them
        scores = torch.zeros(len(all_boxes), num_classes + 1, device=all_boxes.device)
        for i, (cls, score) in enumerate(zip(all_classes, all_scores)):
            scores[i, cls] = score
        merged, _ = fast_rcnn_inference_single_image(
            all_boxes,
            scores,
            shape_hw,
            1e-8,
            self.cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST,
            self.cfg.TEST.DETECTIONS_PER_IMAGE,
        )
        return merged

    def _rescale_detected_boxes(self, augmented_inputs, merged_instances, tfms):
        boxes = merged_instances.pred_boxes.tensor.cpu().numpy()
        return [
            Instances(
                image_size=input["image"].shape[1:3],
                pred_boxes=Boxes(torch.from_numpy(tfm.apply_box(boxes))),
                pred_classes=merged_instances.pred_classes,
                scores=merged_instances.scores,
            )
            for input, tfm in zip(augmented_inputs, tfms)
        ]

    def _reduce_pred_masks(self, outputs, tfms):
        """Averages the (R, 1, M, M) masks of all augmentations, undoing horizontal flips."""
        for output, tfm in zip(outputs, tfms):
            if any(isinstance(t, HFlipTransform) for t in tfm.transforms):
                output.pred_masks = output.pred_masks.flip(dims=[3])
        return torch.mean(torch.stack([o.pred_masks for o in outputs], dim=0), dim=0)
