# -*- coding: utf-8 -*-
# Copyright (c) Facebook, Inc. and its affiliates.
import logging
import numpy as np
from typing import List, Union
import pycocotools.mask as mask_util
import torch
from PIL import Image

from detectron2.structures.boxes import Boxes, BoxMode
from detectron2.structures.instances import Instances
from detectron2.structures.keypoints import Keypoints
from detectron2.structures.masks import BitMasks, PolygonMasks, polygons_to_bitmask
from detectron2.structures.rotated_boxes import RotatedBoxes
from detectron2.utils.file_io import PathManager

from . import transforms as T
from .catalog import MetadataCatalog

__all__ = [
    "SizeMismatchError",
    "convert_image_to_rgb",
    "check_image_size",
    "transform_proposals",
    "transform_instance_annotations",
    "annotations_to_instances",
    "annotations_to_instances_rotated",
    "build_augmentation",
    "build_transform_gen",
    "create_keypoint_hflip_indices",
    "filter_empty_instances",
    "read_image",
]


class SizeMismatchError(ValueError):
    pass


# https://en.wikipedia.org/wiki/YUV#SDTV_with_BT.601
_M_RGB2YUV = [[0.299, 0.587, 0.114], [-0.14713, -0.28886, 0.436], [0.615, -0.51499, -0.10001]]
_M_YUV2RGB = [[1.0, 0.0, 1.13983], [1.0, -0.39465, -0.58060], [1.0, 2.03211, 0.0]]

_EXIF_ORIENT = 274
_EXIF_TRANSPOSE = {
    2: Image.FLIP_LEFT_RIGHT,
    3: Image.ROTATE_180,
    4: Image.FLIP_TOP_BOTTOM,
    5: Image.TRANSPOSE,
    6: Image.ROTATE_270,
    7: Image.TRANSVERSE,
    8: Image.ROTATE_90,
}


def convert_PIL_to_numpy(image, format):
    """format is a PIL mode, "BGR" or "YUV-BT.601" (floats in 0..1 range for Y); None keeps the
    image's own mode. "L" gives HxWx1."""
    if format is not None:
        image = image.convert("RGB" if format in ["BGR", "YUV-BT.601"] else format)
    image = np.asarray(image)
    if format == "L":
        return np.expand_dims(image, -1)
    if format == "BGR":
        return image[:, :, ::-1]
    if format == "YUV-BT.601":
        return np.dot(image / 255.0, np.array(_M_RGB2YUV).T)
    return image


def convert_image_to_rgb(image, format):
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    if format == "BGR":
        return image[:, :, [2, 1, 0]]
    if format == "YUV-BT.601":
        return np.dot(image, np.array(_M_YUV2RGB).T) * 255.0
    if format == "L":
        image = image[:, :, 0]
    return np.asarray(Image.fromarray(image.astype(np.uint8), mode=format).convert("RGB"))


def _apply_exif_orientation(image):
    if not hasattr(image, "getexif"):
        return image
    try:
        exif = image.getexif()
    except Exception:  # PIL fails on some corrupt exif data
        exif = None
    method = None if exif is None else _EXIF_TRANSPOSE.get(exif.get(_EXIF_ORIENT))
    return image if method is None else image.transpose(method)


def read_image(file_name, format=None):
    with PathManager.open(file_name, "rb") as f:
        return convert_PIL_to_numpy(_apply_exif_orientation(Image.open(f)), format)
    raise ValueError(f"Failed to read image at: {file_name}")


def check_image_size(dataset_dict, image):
    """Raises on a width/height the image contradicts, and fills in the ones not given."""
    h, w = image.shape[:2]
    if "width" in dataset_dict or "height" in dataset_dict:
        expected_wh = (dataset_dict["width"], dataset_dict["height"])
        if (w, h) != expected_wh:
            where = " for image " + dataset_dict["file_name"] if "file_name" in dataset_dict else ""
            raise SizeMismatchError(
                "Mismatched image shape{}, got {}, expect {}.".format(where, (w, h), expected_wh)
                + " Please check the width/height in your annotation."
            )
    dataset_dict.setdefault("width", w)
    dataset_dict.setdefault("height", h)


def transform_proposals(dataset_dict, image_shape, transforms, *, proposal_topk, min_box_size=0):
    """Replaces the precomputed proposal fields of dataset_dict by "proposals", an Instances
    with the transformed, clipped, non-empty top proposals."""
    if "proposal_boxes" not in dataset_dict:
        return
    boxes = Boxes(
        transforms.apply_box(
            BoxMode.convert(
                dataset_dict.pop("proposal_boxes"),
                dataset_dict.pop("proposal_bbox_mode"),
                BoxMode.XYXY_ABS,
            )
        )
    )
    logits = torch.as_tensor(dataset_dict.pop("proposal_objectness_logits").astype("float32"))
    boxes.clip(image_shape)
    keep = boxes.nonempty(threshold=min_box_size)
    proposals = Instances(image_shape)
    proposals.proposal_boxes = boxes[keep][:proposal_topk]
    proposals.objectness_logits = logits[keep][:proposal_topk]
    dataset_dict["proposals"] = proposals


def get_bbox(annotation):
    return BoxMode.convert(annotation["bbox"], annotation["bbox_mode"], BoxMode.XYXY_ABS)


def transform_instance_annotations(
    annotation, transforms, image_size, *, keypoint_hflip_indices=None
):
    """Transforms box, segmentation and keypoints of one annotation dict in place and returns
    it; image_size is (h, w) after the transforms, and the box comes out XYXY_ABS."""
    if isinstance(transforms, (tuple, list)):
        transforms = T.TransformList(transforms)
    bbox = transforms.apply_box(np.array([get_bbox(annotation)]))[0].clip(min=0)
    h, w = image_size
    annotation["bbox"] = np.minimum(bbox, [w, h, w, h])
    annotation["bbox_mode"] = BoxMode.XYXY_ABS

    if "segmentation" in annotation:
        segm = annotation["segmentation"]
        if isinstance(segm, list):
            polygons = transforms.apply_polygons([np.asarray(p).reshape(-1, 2) for p in segm])
            annotation["segmentation"] = [p.reshape(-1) for p in polygons]
        elif isinstance(segm, dict):
            mask = transforms.apply_segmentation(mask_util.decode(segm))
            assert tuple(mask.shape[:2]) == image_size
            annotation["segmentation"] = mask
        else:
            raise ValueError(
                "Cannot transform segmentation of type '{}'!"
                "Supported types are: polygons as list[list[float] or ndarray],"
                " COCO-style RLE as a dict.".format(type(segm))
            )

    if "keypoints" in annotation:
        annotation["keypoints"] = transform_keypoint_annotations(
            annotation["keypoints"], transforms, image_size, keypoint_hflip_indices
        )
    return annotation


def transform_keypoint_annotations(keypoints, transforms, image_size, keypoint_hflip_indices=None):
    """Returns the keypoints as an (N, 3) float64 array of (x, y, visibility); points that
    leave the image become invisible, and invisible points are all zero."""
    keypoints = np.asarray(keypoints, dtype="float64").reshape(-1, 3)
    xy = transforms.apply_coords(keypoints[:, :2])
    inside = ((xy >= 0) & (xy <= np.array(image_size[::-1]))).all(axis=1)
    keypoints[:, :2] = xy
    keypoints[~inside, 2] = 0

    # An odd number of horizontal flips swaps left and right keypoints.
    if sum(isinstance(t, T.HFlipTransform) for t in transforms.transforms) % 2 == 1:
        if keypoint_hflip_indices is None:
            raise ValueError("Cannot flip keypoints without providing flip indices!")
        if len(keypoints) != len(keypoint_hflip_indices):
            raise ValueError(
                "Keypoint data has {} points, but metadata "
                "contains {} points!".format(len(keypoints), len(keypoint_hflip_indices))
            )
        keypoints = keypoints[np.asarray(keypoint_hflip_indices, dtype=np.int32), :]

    keypoints[keypoints[:, 2] == 0] = 0
    return keypoints


def _to_bitmask(segm, image_size):
    if isinstance(segm, list):
        return polygons_to_bitmask(segm, *image_size)
    if isinstance(segm, dict):
        return mask_util.decode(segm)
    if isinstance(segm, np.ndarray):
        assert segm.ndim == 2, "Expect segmentation of 2 dimensions, got {}.".format(segm.ndim)
        return segm
    raise ValueError(
        "Cannot convert segmentation of type '{}' to BitMasks!"
        "Supported types are: polygons as list[list[float] or ndarray],"
        " COCO-style RLE as a dict, or a binary segmentation mask "
        " in a 2D numpy array of shape HxW.".format(type(segm))
    )


def annotations_to_instances(annos, image_size, mask_format="polygon"):
    target = Instances(image_size)
    target.gt_boxes = Boxes(
        np.stack([get_bbox(obj) for obj in annos]) if len(annos) else np.zeros((0, 4))
    )
    target.gt_classes = torch.tensor([int(obj["category_id"]) for obj in annos], dtype=torch.int64)

    if len(annos) and "segmentation" in annos[0]:
        segms = [obj["segmentation"] for obj in annos]
        if mask_format == "polygon":
            try:
                masks = PolygonMasks(segms)
            except ValueError as e:
                raise ValueError(
                    "Failed to use mask_format=='polygon' from the given annotations!"
                ) from e
        else:
            assert mask_format == "bitmask", mask_format
            masks = BitMasks(
                torch.stack(
                    [
                        torch.from_numpy(np.ascontiguousarray(_to_bitmask(segm, image_size)))
                        for segm in segms
                    ]
                )
            )
        target.gt_masks = masks

    if len(annos) and "keypoints" in annos[0]:
        target.gt_keypoints = Keypoints([obj.get("keypoints", []) for obj in annos])
    return target


def annotations_to_instances_rotated(annos, image_size):
    target = Instances(image_size)
    target.gt_boxes = RotatedBoxes([obj["bbox"] for obj in annos])
    target.gt_boxes.clip(image_size)
    target.gt_classes = torch.tensor([obj["category_id"] for obj in annos], dtype=torch.int64)
    return target


def filter_empty_instances(
    instances, by_box=True, by_mask=True, box_threshold=1e-5, return_mask=False
):
    assert by_box or by_mask
    keep = instances.gt_boxes.nonempty(threshold=box_threshold) if by_box else None
    if by_mask and instances.has("gt_masks"):
        nonempty = instances.gt_masks.nonempty()
        keep = nonempty if keep is None else keep & nonempty
    # Asked to filter by masks alone on instances without masks: nothing to do.
    if keep is None:
        return instances
    return (instances[keep], keep) if return_mask else instances[keep]


def _shared_metadata(key, dataset_names):
    if isinstance(dataset_names, str):
        dataset_names = [dataset_names]
    check_metadata_consistency(key, dataset_names)
    return getattr(MetadataCatalog.get(dataset_names[0]), key)


def create_keypoint_hflip_indices(dataset_names: Union[str, List[str]]) -> List[int]:
    names = _shared_metadata("keypoint_names", dataset_names)
    flip_map = dict(_shared_metadata("keypoint_flip_map", dataset_names))
    flip_map.update({v: k for k, v in flip_map.items()})
    return [names.index(flip_map.get(name, name)) for name in names]


def get_fed_loss_cls_weights(dataset_names: Union[str, List[str]], freq_weight_power=1.0):
    counts = sorted(_shared_metadata("class_image_count", dataset_names), key=lambda x: x["id"])
    return torch.tensor([c["image_count"] for c in counts]).float() ** freq_weight_power


def gen_crop_transform_with_instance(crop_size, image_size, instance):
    """A random crop of crop_size (h, w) that contains the center of the instance's box."""
    crop_size = np.asarray(crop_size, dtype=np.int32)
    bbox = get_bbox(instance)
    center_yx = (bbox[1] + bbox[3]) * 0.5, (bbox[0] + bbox[2]) * 0.5
    assert (
        image_size[0] >= center_yx[0] and image_size[1] >= center_yx[1]
    ), "The annotation bounding box is outside of the image!"
    assert (
        image_size[0] >= crop_size[0] and image_size[1] >= crop_size[1]
    ), "Crop size is larger than image size!"

    min_yx = np.maximum(np.floor(center_yx).astype(np.int32) - crop_size, 0)
    max_yx = np.minimum(
        np.maximum(np.asarray(image_size, dtype=np.int32) - crop_size, 0),
        np.ceil(center_yx).astype(np.int32),
    )
    y0 = np.random.randint(min_yx[0], max_yx[0] + 1)
    x0 = np.random.randint(min_yx[1], max_yx[1] + 1)
    return T.CropTransform(x0, y0, crop_size[1], crop_size[0])


def check_metadata_consistency(key, dataset_names):
    logger = logging.getLogger(__name__)
    entries = [getattr(MetadataCatalog.get(d), key) for d in dataset_names]
    for name, entry in zip(dataset_names, entries):
        if entry != entries[0]:
            for n, e in ((name, entry), (dataset_names[0], entries[0])):
                logger.error("Metadata '{}' for dataset '{}' is '{}'".format(key, n, str(e)))
            raise ValueError("Datasets have different metadata '{}'!".format(key))


def build_augmentation(cfg, is_train):
    if is_train:
        min_size = cfg.INPUT.MIN_SIZE_TRAIN
        max_size = cfg.INPUT.MAX_SIZE_TRAIN
        sample_style = cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING
    else:
        min_size = cfg.INPUT.MIN_SIZE_TEST
        max_size = cfg.INPUT.MAX_SIZE_TEST
        sample_style = "choice"
    augmentation = [T.ResizeShortestEdge(min_size, max_size, sample_style)]
    flip = cfg.INPUT.RANDOM_FLIP
    if is_train and flip != "none":
        augmentation.append(
            T.RandomFlip(horizontal=flip == "horizontal", vertical=flip == "vertical")
        )
    return augmentation


build_transform_gen = build_augmentation
