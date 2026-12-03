# Copyright (c) Facebook, Inc. and its affiliates.
import copy
import numpy as np
import torch
from fvcore.transforms import HFlipTransform, TransformList
from torch.nn import functional as F

from detectron2.data.transforms.augmentation import apply_transform_gens
from detectron2.data.transforms.augmentation_impl import RandomRotation
from detectron2.data.transforms.transform import RotationTransform
from detectron2.modeling.postprocessing import detector_postprocess
from detectron2.modeling.test_time_augmentation import DatasetMapperTTA, GeneralizedRCNNWithTTA

from ..converters.hflip import HFlipConverter

_AVERAGED_ATTRIBUTES = ["coarse_segm", "fine_segm", "u", "v"]


class DensePoseDatasetMapperTTA(DatasetMapperTTA):
    """Adds to the augmented inputs the image rotated by each angle of TEST.AUG.ROTATION_ANGLES."""

    def __init__(self, cfg):
        super().__init__(cfg=cfg)
        self.angles = cfg.TEST.AUG.ROTATION_ANGLES

    def __call__(self, dataset_dict):
        ret = super().__call__(dataset_dict=dataset_dict)
        numpy_image = dataset_dict["image"].permute(1, 2, 0).numpy()
        # every TransformList of the base mapper starts with its resize (or no-op) transform
        pre_tfm = ret[-1]["transforms"].transforms[0]
        for angle in self.angles:
            rotate = RandomRotation(angle=angle, expand=True)
            new_numpy_image, tfms = apply_transform_gens([rotate], np.copy(numpy_image))
            dic = copy.deepcopy(dataset_dict)
            dic["transforms"] = TransformList([pre_tfm] + tfms.transforms)
            dic["image"] = torch.from_numpy(
                np.ascontiguousarray(new_numpy_image.transpose(2, 0, 1))
            )
            ret.append(dic)
        return ret


class DensePoseGeneralizedRCNNWithTTA(GeneralizedRCNNWithTTA):
    def __init__(self, cfg, model, transform_data, tta_mapper=None, batch_size=1):
        """
        `transform_data` (DensePoseTransformData) holds the label symmetries used to undo
        horizontal flips; `tta_mapper` defaults to `DatasetMapperTTA(cfg)`.
        """
        self._transform_data = transform_data.to(model.device)
        super().__init__(cfg=cfg, model=model, tta_mapper=tta_mapper, batch_size=batch_size)

    def _inference_one_image(self, input):
        orig_shape = (input["height"], input["width"])
        # Resizing uint8 images gives a slightly higher box AP, but a lower DensePose AP.
        input["image"] = input["image"].to(torch.uint8)
        augmented_inputs, tfms = self._get_augmented_inputs(input)
        with self._turn_off_roi_heads(["mask_on", "keypoint_on", "densepose_on"]):
            all_boxes, all_scores, all_classes = self._get_augmented_boxes(augmented_inputs, tfms)
        merged_instances = self._merge_detections(all_boxes, all_scores, all_classes, orig_shape)

        if self.cfg.MODEL.MASK_ON or self.cfg.MODEL.DENSEPOSE_ON:
            augmented_instances = self._rescale_detected_boxes(
                augmented_inputs, merged_instances, tfms
            )
            outputs = self._batch_inference(augmented_inputs, augmented_instances)
            del augmented_inputs, augmented_instances
            if self.cfg.MODEL.MASK_ON:
                merged_instances.pred_masks = self._reduce_pred_masks(outputs, tfms)
            if self.cfg.MODEL.DENSEPOSE_ON:
                merged_instances.pred_densepose = self._reduce_pred_densepose(outputs, tfms)
            merged_instances = detector_postprocess(merged_instances, *orig_shape)
        return {"instances": merged_instances}

    def _get_augmented_boxes(self, augmented_inputs, tfms):
        """As in the base class, but boxes of rotated images are left out."""
        outputs = self._batch_inference(augmented_inputs)
        all_boxes = []
        all_scores = []
        all_classes = []
        for output, tfm in zip(outputs, tfms):
            if not any(isinstance(t, RotationTransform) for t in tfm.transforms):
                pred_boxes = output.pred_boxes.tensor
                original_pred_boxes = tfm.inverse().apply_box(pred_boxes.cpu().numpy())
                all_boxes.append(torch.from_numpy(original_pred_boxes).to(pred_boxes.device))
                all_scores.extend(output.scores)
                all_classes.extend(output.pred_classes)
        return torch.cat(all_boxes, dim=0), all_scores, all_classes

    def _reduce_pred_densepose(self, outputs, tfms):
        """Averages the predictions after undoing rotations and flips (resizes need no undoing)."""
        for idx, (output, tfm) in enumerate(zip(outputs, tfms)):
            densepose = output.pred_densepose
            for t in tfm.transforms:
                for attr in _AVERAGED_ATTRIBUTES:
                    setattr(
                        densepose,
                        attr,
                        _inverse_rotation(getattr(densepose, attr), output.pred_boxes.tensor, t),
                    )
            if any(isinstance(t, HFlipTransform) for t in tfm.transforms):
                output.pred_densepose = HFlipConverter.convert(densepose, self._transform_data)
            self._incremental_avg_dp(outputs[0].pred_densepose, output.pred_densepose, idx)
        return outputs[0].pred_densepose

    def _incremental_avg_dp(self, avg, new_el, idx):
        """Running average: avg_(n + 1) = avg_n + (x_(n + 1) - avg_n) / (n + 1)."""
        for attr in _AVERAGED_ATTRIBUTES:
            setattr(avg, attr, (getattr(avg, attr) * idx + getattr(new_el, attr)) / (idx + 1))
            if idx:
                # free the memory of what has been averaged
                setattr(new_el, attr, None)
        return avg


def _inverse_rotation(densepose_attrs, boxes, transform):
    """
    Rotates the predictions [N, C, H, W] made in the boxes of a rotated image back to the
    original image; they are returned unchanged for other transforms.
    """
    if len(boxes) == 0 or not isinstance(transform, RotationTransform):
        return densepose_attrs
    boxes = boxes.int().cpu().numpy()
    wh_boxes = boxes[:, 2:] - boxes[:, :2]
    inv_boxes = rotate_box_inverse(transform, boxes).astype(int)
    # half the size difference between the boxes in the original and in the rotated image
    wh_diff = (inv_boxes[:, 2:] - inv_boxes[:, :2] - wh_boxes) // 2
    rotation_matrix = torch.tensor([transform.rm_image]).to(device=densepose_attrs.device).float()
    rotation_matrix[:, :, -1] = 0
    # The rotation needs room for both boxes: pad by the positive differences, crop the negative.
    l_bds = np.maximum(0, -wh_diff)
    for i in range(len(densepose_attrs)):
        if min(wh_boxes[i]) <= 0:
            continue
        attr = F.interpolate(
            densepose_attrs[[i]].clone(), wh_boxes[i].tolist()[::-1], mode="bilinear"
        )
        attr = F.pad(attr, tuple(np.repeat(np.maximum(0, wh_diff[i]), 2)))
        attr = F.grid_sample(attr, F.affine_grid(rotation_matrix, size=attr.shape))
        r_bds = attr.shape[2:][::-1] - l_bds[i]
        attr = attr[:, :, l_bds[i][1] : r_bds[1], l_bds[i][0] : r_bds[0]]
        if min(attr.shape) > 0:
            attr = F.interpolate(attr, densepose_attrs.shape[-2:], mode="bilinear")
            # a tiny background score fills the padded zones
            attr[:, 0] += 1e-10
            densepose_attrs[i] = attr
    return densepose_attrs


def rotate_box_inverse(rot_tfm, rotated_box):
    """
    Inverts the rotation of [N, 4] XYXY boxes and shrinks them to the size they had before
    the rotation, which enlarged them to surround the tilted boxes.
    """
    invrot_box = rot_tfm.inverse().apply_box(rotated_box)
    h, w = rotated_box[:, 3] - rotated_box[:, 1], rotated_box[:, 2] - rotated_box[:, 0]
    ih, iw = invrot_box[:, 3] - invrot_box[:, 1], invrot_box[:, 2] - invrot_box[:, 0]
    assert 2 * rot_tfm.abs_sin**2 != 1, "45 degrees angle can't be inverted"
    denominator = 1 - 2 * rot_tfm.abs_sin**2
    orig_h = (h * rot_tfm.abs_cos - w * rot_tfm.abs_sin) / denominator
    orig_w = (w * rot_tfm.abs_cos - h * rot_tfm.abs_sin) / denominator
    invrot_box[:, 0] += (iw - orig_w) / 2
    invrot_box[:, 1] += (ih - orig_h) / 2
    invrot_box[:, 2] -= (iw - orig_w) / 2
    invrot_box[:, 3] -= (ih - orig_h) / 2
    return invrot_box
