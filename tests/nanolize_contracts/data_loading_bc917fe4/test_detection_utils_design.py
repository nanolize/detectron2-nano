import copy

import numpy as np
import pycocotools.mask as mask_util
import pytest
import torch
from PIL import Image

from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.data import detection_utils
from detectron2.data import transforms as T
from detectron2.structures import BitMasks, Boxes, BoxMode, Instances, PolygonMasks


def write_png(path, array, orientation=None):
    image = Image.fromarray(array)
    if orientation is None:
        image.save(str(path))
    else:
        exif = image.getexif()
        exif[274] = orientation
        image.save(str(path), exif=exif)
    return str(path)


def small_rgb():
    return np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3) * 10


# ---------------------------------------------------------------- read_image


def test_read_image_formats(tmp_path):
    arr = small_rgb()
    path = write_png(tmp_path / "a.png", arr)

    as_is = detection_utils.read_image(path)
    assert as_is.dtype == np.uint8
    assert as_is.tolist() == arr.tolist()

    rgb = detection_utils.read_image(path, format="RGB")
    assert rgb.shape == (2, 3, 3)
    assert rgb.tolist() == arr.tolist()

    bgr = detection_utils.read_image(path, format="BGR")
    assert bgr.dtype == np.uint8
    assert bgr.tolist() == arr[:, :, ::-1].tolist()

    gray = detection_utils.read_image(path, format="L")
    assert gray.shape == (2, 3, 1)
    assert gray.dtype == np.uint8
    expected = np.asarray(Image.fromarray(arr).convert("L"))
    assert gray[:, :, 0].tolist() == expected.tolist()


def test_read_image_yuv_is_float_and_scaled(tmp_path):
    arr = np.zeros((1, 2, 3), dtype=np.uint8)
    arr[0, 1] = 255
    path = write_png(tmp_path / "bw.png", arr)
    yuv = detection_utils.read_image(path, format="YUV-BT.601")
    assert yuv.shape == (1, 2, 3)
    assert yuv.dtype.kind == "f"
    np.testing.assert_allclose(yuv[0, 0], [0.0, 0.0, 0.0], atol=1e-9)
    # white: Y is 1, the chroma rows of the matrix sum to (almost) zero
    np.testing.assert_allclose(yuv[0, 1], [1.0, 0.00001, 0.0], atol=1e-6)

    red = np.zeros((1, 1, 3), dtype=np.uint8)
    red[0, 0, 0] = 255
    yuv = detection_utils.read_image(write_png(tmp_path / "r.png", red), format="YUV-BT.601")
    np.testing.assert_allclose(yuv[0, 0], [0.299, -0.14713, 0.615], atol=1e-6)


@pytest.mark.parametrize(
    "orientation, expected",
    [
        (1, [[0, 3, 6], [9, 12, 15]]),
        (2, [[6, 3, 0], [15, 12, 9]]),
        (3, [[15, 12, 9], [6, 3, 0]]),
        (4, [[9, 12, 15], [0, 3, 6]]),
        (5, [[0, 9], [3, 12], [6, 15]]),
        (6, [[9, 0], [12, 3], [15, 6]]),
        (7, [[15, 6], [12, 3], [9, 0]]),
        (8, [[6, 15], [3, 12], [0, 9]]),
    ],
)
def test_read_image_applies_exif_orientation(tmp_path, orientation, expected):
    arr = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    path = write_png(tmp_path / "o.png", arr, orientation=orientation)
    img = detection_utils.read_image(path, "RGB")
    assert img.ndim == 3
    assert img.dtype == np.uint8
    assert img[:, :, 0].tolist() == expected
    assert img[:, :, 2].tolist() == (np.asarray(expected) + 2).tolist()


def test_read_image_exif_landscape_is_not_transposed(tmp_path):
    # a landscape picture stored rotated, as a camera does (orientation 5)
    stored = np.zeros((18, 12, 3), dtype=np.uint8)
    path = write_png(tmp_path / "landscape.png", stored, orientation=5)
    img = detection_utils.read_image(path, "RGB")
    assert img.ndim == 3
    assert img.dtype == np.uint8
    assert img.shape == (12, 18, 3)


def test_read_image_missing_file(tmp_path):
    with pytest.raises(OSError):
        detection_utils.read_image(str(tmp_path / "missing.png"), "RGB")


# ------------------------------------------------------ convert_image_to_rgb


def test_convert_image_to_rgb_bgr_numpy_and_tensor():
    arr = small_rgb()
    out = detection_utils.convert_image_to_rgb(arr, "BGR")
    assert isinstance(out, np.ndarray)
    assert out.tolist() == arr[:, :, ::-1].tolist()

    out = detection_utils.convert_image_to_rgb(torch.from_numpy(arr), "BGR")
    assert isinstance(out, np.ndarray)
    assert out.tolist() == arr[:, :, ::-1].tolist()


def test_convert_image_to_rgb_rgb_and_gray():
    arr = small_rgb()
    out = detection_utils.convert_image_to_rgb(arr.astype(np.float32) + 0.75, "RGB")
    assert out.dtype == np.uint8
    assert out.tolist() == arr.tolist()

    gray = np.array([[[0], [100]], [[200], [255]]], dtype=np.uint8)
    out = detection_utils.convert_image_to_rgb(gray, "L")
    assert out.shape == (2, 2, 3)
    assert out.dtype == np.uint8
    assert out.tolist() == np.repeat(gray, 3, axis=2).tolist()


def test_convert_image_to_rgb_yuv():
    yuv = np.array([[[1.0, 0.0, 0.0], [0.5, 0.1, -0.2]]])
    out = detection_utils.convert_image_to_rgb(yuv, "YUV-BT.601")
    assert out.shape == (1, 2, 3)
    np.testing.assert_allclose(out[0, 0], [255.0, 255.0, 255.0], rtol=1e-9)
    expected = (
        np.array(
            [
                0.5 + 1.13983 * -0.2,
                0.5 - 0.39465 * 0.1 - 0.58060 * -0.2,
                0.5 + 2.03211 * 0.1,
            ]
        )
        * 255.0
    )
    np.testing.assert_allclose(out[0, 1], expected, rtol=1e-9)


def test_yuv_round_trip_through_read_and_convert(tmp_path):
    arr = small_rgb()
    path = write_png(tmp_path / "a.png", arr)
    yuv = detection_utils.read_image(path, "YUV-BT.601")
    back = detection_utils.convert_image_to_rgb(yuv, "YUV-BT.601")
    np.testing.assert_allclose(back, arr.astype(np.float64), atol=0.05)


# ---------------------------------------------------------- check_image_size


def test_check_image_size_fills_missing_size():
    image = np.zeros((4, 7, 3), dtype=np.uint8)
    d = {"file_name": "x.jpg"}
    assert detection_utils.check_image_size(d, image) is None
    assert d == {"file_name": "x.jpg", "width": 7, "height": 4}


def test_check_image_size_matching_size_is_kept():
    image = np.zeros((4, 7, 3), dtype=np.uint8)
    d = {"width": 7, "height": 4}
    detection_utils.check_image_size(d, image)
    assert d == {"width": 7, "height": 4}


def test_check_image_size_mismatch_with_file_name():
    image = np.zeros((4, 7, 3), dtype=np.uint8)
    d = {"file_name": "x.jpg", "width": 7, "height": 5}
    with pytest.raises(detection_utils.SizeMismatchError) as info:
        detection_utils.check_image_size(d, image)
    assert isinstance(info.value, ValueError)
    assert str(info.value) == (
        "Mismatched image shape for image x.jpg, got (7, 4), expect (7, 5)."
        " Please check the width/height in your annotation."
    )


def test_check_image_size_mismatch_without_file_name():
    image = np.zeros((4, 7, 3), dtype=np.uint8)
    with pytest.raises(detection_utils.SizeMismatchError) as info:
        detection_utils.check_image_size({"width": 4, "height": 7}, image)
    assert str(info.value) == (
        "Mismatched image shape, got (7, 4), expect (4, 7)."
        " Please check the width/height in your annotation."
    )


# -------------------------------------------------------- transform_proposals


def proposal_dict():
    return {
        "image_id": 1,
        "proposal_boxes": np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [5.0, 5.0, 30.0, 30.0],
                [15.0, 2.0, 0.0, 5.0],
                [1.0, 1.0, 2.0, 3.0],
            ]
        ),
        "proposal_objectness_logits": np.array([4.0, 3.0, 2.0, 1.0]),
        "proposal_bbox_mode": BoxMode.XYWH_ABS,
    }


def test_transform_proposals_converts_clips_filters_and_keeps_topk():
    d = proposal_dict()
    detection_utils.transform_proposals(d, (20, 20), T.TransformList([]), proposal_topk=2)
    assert sorted(d.keys()) == ["image_id", "proposals"]
    proposals = d["proposals"]
    assert isinstance(proposals, Instances)
    assert proposals.image_size == (20, 20)
    assert isinstance(proposals.proposal_boxes, Boxes)
    # the second box is clipped to the image, the zero-width one is dropped
    assert proposals.proposal_boxes.tensor.tolist() == [
        [0.0, 0.0, 10.0, 10.0],
        [5.0, 5.0, 20.0, 20.0],
    ]
    assert proposals.objectness_logits.dtype == torch.float32
    assert proposals.objectness_logits.tolist() == [4.0, 3.0]


def test_transform_proposals_drops_empty_boxes_before_topk():
    d = proposal_dict()
    detection_utils.transform_proposals(d, (20, 20), T.TransformList([]), proposal_topk=10)
    proposals = d["proposals"]
    assert len(proposals) == 3
    assert proposals.proposal_boxes.tensor.tolist() == [
        [0.0, 0.0, 10.0, 10.0],
        [5.0, 5.0, 20.0, 20.0],
        [1.0, 1.0, 3.0, 4.0],
    ]
    assert proposals.objectness_logits.tolist() == [4.0, 3.0, 1.0]


def test_transform_proposals_min_box_size_is_exclusive():
    d = proposal_dict()
    # sides of the last box are 2 and 3: a threshold of 2 removes it
    detection_utils.transform_proposals(
        d, (20, 20), T.TransformList([]), proposal_topk=10, min_box_size=2
    )
    assert d["proposals"].objectness_logits.tolist() == [4.0, 3.0]

    d = proposal_dict()
    detection_utils.transform_proposals(
        d, (20, 20), T.TransformList([]), proposal_topk=10, min_box_size=1.5
    )
    assert d["proposals"].objectness_logits.tolist() == [4.0, 3.0, 1.0]


def test_transform_proposals_applies_transforms():
    d = proposal_dict()
    transforms = T.TransformList([T.HFlipTransform(20)])
    detection_utils.transform_proposals(d, (20, 20), transforms, proposal_topk=1)
    assert d["proposals"].proposal_boxes.tensor.tolist() == [[10.0, 0.0, 20.0, 10.0]]
    assert d["proposals"].objectness_logits.tolist() == [4.0]


def test_transform_proposals_without_proposals_leaves_dict_alone():
    d = {"image_id": 3, "width": 5}
    detection_utils.transform_proposals(d, (20, 20), T.TransformList([]), proposal_topk=2)
    assert d == {"image_id": 3, "width": 5}


# --------------------------------------------- transform_instance_annotations


def test_transform_annotation_box_modes_and_clipping():
    anno = {"bbox": [10.0, 20.0, 100.0, 50.0], "bbox_mode": BoxMode.XYWH_ABS, "category_id": 1}
    out = detection_utils.transform_instance_annotations(anno, T.TransformList([]), (60, 80))
    # converted to XYXY (10, 20, 110, 70) and clipped to width 80, height 60
    assert out["bbox"].tolist() == [10.0, 20.0, 80.0, 60.0]
    assert out["bbox_mode"] == BoxMode.XYXY_ABS
    assert out["category_id"] == 1
    # the input dict is modified in place
    assert anno["bbox"].tolist() == [10.0, 20.0, 80.0, 60.0]
    assert anno["bbox_mode"] == BoxMode.XYXY_ABS


def test_transform_annotation_negative_coordinates_clip_to_zero():
    anno = {"bbox": [5.0, 5.0, 30.0, 15.0], "bbox_mode": BoxMode.XYXY_ABS}
    crop = T.CropTransform(10, 10, 15, 20)
    out = detection_utils.transform_instance_annotations(anno, [crop], (20, 15))
    assert out["bbox"].tolist() == [0.0, 0.0, 15.0, 5.0]


def test_transform_annotation_accepts_list_and_tuple_of_transforms():
    for transforms in ([T.HFlipTransform(40)], (T.HFlipTransform(40),)):
        anno = {
            "bbox": [0.0, 0.0, 10.0, 10.0],
            "bbox_mode": BoxMode.XYXY_ABS,
            "segmentation": [[0.0, 0.0, 10.0, 0.0, 10.0, 10.0]],
        }
        out = detection_utils.transform_instance_annotations(anno, transforms, (40, 40))
        assert out["bbox"].tolist() == [30.0, 0.0, 40.0, 10.0]
        assert len(out["segmentation"]) == 1
        assert out["segmentation"][0].shape == (6,)
        assert out["segmentation"][0].tolist() == [40.0, 0.0, 30.0, 0.0, 30.0, 10.0]


def test_transform_annotation_rle_becomes_mask():
    mask = np.zeros((6, 8), dtype=np.uint8, order="F")
    mask[1:3, 0:2] = 1
    rle = mask_util.encode(mask)
    anno = {"bbox": [0, 1, 2, 3], "bbox_mode": BoxMode.XYXY_ABS, "segmentation": rle}
    out = detection_utils.transform_instance_annotations(
        anno, T.TransformList([T.HFlipTransform(8)]), (6, 8)
    )
    assert isinstance(out["segmentation"], np.ndarray)
    assert out["segmentation"].shape == (6, 8)
    assert out["segmentation"].tolist() == mask[:, ::-1].tolist()
    assert out["bbox"].tolist() == [6.0, 1.0, 8.0, 3.0]


def test_transform_annotation_rejects_unknown_segmentation():
    anno = {"bbox": [0, 1, 2, 3], "bbox_mode": BoxMode.XYXY_ABS, "segmentation": "nope"}
    with pytest.raises(ValueError) as info:
        detection_utils.transform_instance_annotations(anno, T.TransformList([]), (6, 8))
    assert str(info.value) == (
        "Cannot transform segmentation of type '<class 'str'>'!"
        "Supported types are: polygons as list[list[float] or ndarray],"
        " COCO-style RLE as a dict."
    )


def test_transform_annotation_keypoints_without_flip():
    anno = {
        "bbox": [0, 0, 10, 10],
        "bbox_mode": BoxMode.XYXY_ABS,
        # one inside, one outside after the crop, one unlabeled
        "keypoints": [12.0, 14.0, 2.0, 2.0, 3.0, 2.0, 15.0, 15.0, 0.0],
    }
    crop = T.CropTransform(10, 10, 10, 10)
    out = detection_utils.transform_instance_annotations(anno, [crop], (10, 10))
    assert out["keypoints"].shape == (3, 3)
    assert out["keypoints"].dtype == np.float64
    assert out["keypoints"].tolist() == [[2.0, 4.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_transform_annotation_keypoint_on_boundary_stays_visible():
    anno = {
        "bbox": [0, 0, 10, 10],
        "bbox_mode": BoxMode.XYXY_ABS,
        "keypoints": [0.0, 0.0, 1.0, 10.0, 8.0, 1.0, 10.5, 8.0, 1.0],
    }
    out = detection_utils.transform_instance_annotations(anno, T.TransformList([]), (8, 10))
    assert out["keypoints"].tolist() == [[0.0, 0.0, 1.0], [10.0, 8.0, 1.0], [0.0, 0.0, 0.0]]


def test_transform_annotation_flips_keypoints_with_indices():
    anno = {
        "bbox": [0, 0, 10, 10],
        "bbox_mode": BoxMode.XYXY_ABS,
        "keypoints": [1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 1.0],
    }
    out = detection_utils.transform_instance_annotations(
        anno,
        T.TransformList([T.HFlipTransform(20)]),
        (20, 20),
        keypoint_hflip_indices=[0, 2, 1],
    )
    assert out["keypoints"].tolist() == [[19.0, 1.0, 2.0], [17.0, 3.0, 1.0], [18.0, 2.0, 2.0]]

    # two flips cancel: no swap, and no indices are needed
    anno = {
        "bbox": [0, 0, 10, 10],
        "bbox_mode": BoxMode.XYXY_ABS,
        "keypoints": [1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 1.0],
    }
    twice = T.TransformList([T.HFlipTransform(20), T.HFlipTransform(20)])
    out = detection_utils.transform_instance_annotations(anno, twice, (20, 20))
    assert out["keypoints"].tolist() == [[1.0, 1.0, 2.0], [2.0, 2.0, 2.0], [3.0, 3.0, 1.0]]


def test_transform_annotation_flip_errors():
    def anno():
        return {
            "bbox": [0, 0, 10, 10],
            "bbox_mode": BoxMode.XYXY_ABS,
            "keypoints": [1.0, 1.0, 2.0, 2.0, 2.0, 2.0],
        }

    flip = T.TransformList([T.HFlipTransform(20)])
    with pytest.raises(ValueError) as info:
        detection_utils.transform_instance_annotations(anno(), flip, (20, 20))
    assert str(info.value) == "Cannot flip keypoints without providing flip indices!"

    with pytest.raises(ValueError) as info:
        detection_utils.transform_instance_annotations(
            anno(), flip, (20, 20), keypoint_hflip_indices=[0, 2, 1]
        )
    assert str(info.value) == "Keypoint data has 2 points, but metadata contains 3 points!"


# -------------------------------------------------- annotations_to_instances


def test_annotations_to_instances_empty():
    inst = detection_utils.annotations_to_instances([], (40, 30))
    assert isinstance(inst, Instances)
    assert len(inst) == 0
    assert inst.image_size == (40, 30)
    assert tuple(inst.gt_boxes.tensor.shape) == (0, 4)
    assert inst.gt_classes.dtype == torch.int64
    assert inst.gt_classes.tolist() == []
    assert not inst.has("gt_masks")
    assert not inst.has("gt_keypoints")
    assert sorted(inst.get_fields().keys()) == ["gt_boxes", "gt_classes"]


def test_annotations_to_instances_boxes_and_classes():
    annos = [
        {"bbox": [1.0, 2.0, 3.0, 4.0], "bbox_mode": BoxMode.XYWH_ABS, "category_id": 5},
        {"bbox": [0.0, 0.0, 7.0, 9.0], "bbox_mode": BoxMode.XYXY_ABS, "category_id": 2.0},
    ]
    inst = detection_utils.annotations_to_instances(annos, (40, 30))
    assert len(inst) == 2
    assert isinstance(inst.gt_boxes, Boxes)
    assert inst.gt_boxes.tensor.tolist() == [[1.0, 2.0, 4.0, 6.0], [0.0, 0.0, 7.0, 9.0]]
    assert inst.gt_classes.dtype == torch.int64
    assert inst.gt_classes.tolist() == [5, 2]
    assert not inst.has("gt_masks")


def test_annotations_to_instances_polygon_masks():
    annos = [
        {
            "bbox": [0.0, 0.0, 4.0, 4.0],
            "bbox_mode": BoxMode.XYXY_ABS,
            "category_id": 0,
            "segmentation": [[0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0]],
        },
        {
            "bbox": [1.0, 1.0, 3.0, 3.0],
            "bbox_mode": BoxMode.XYXY_ABS,
            "category_id": 1,
            "segmentation": [[1.0, 1.0, 3.0, 1.0, 3.0, 3.0], [0.0, 0.0, 1.0, 0.0, 1.0, 1.0]],
        },
    ]
    inst = detection_utils.annotations_to_instances(annos, (8, 8))
    assert isinstance(inst.gt_masks, PolygonMasks)
    assert len(inst.gt_masks) == 2
    assert [len(p) for p in inst.gt_masks.polygons] == [1, 2]
    assert inst.gt_masks.polygons[0][0].tolist() == [0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0]


def test_annotations_to_instances_bitmask_from_every_kind():
    square = np.zeros((6, 6), dtype=np.uint8, order="F")
    square[1:3, 2:5] = 1
    base = {"bbox": [0.0, 0.0, 4.0, 4.0], "bbox_mode": BoxMode.XYXY_ABS, "category_id": 0}
    annos = [
        dict(base, segmentation=[[0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0]]),
        dict(base, segmentation=mask_util.encode(square)),
        dict(base, segmentation=square[:, ::-1]),
    ]
    inst = detection_utils.annotations_to_instances(annos, (6, 6), mask_format="bitmask")
    assert isinstance(inst.gt_masks, BitMasks)
    assert tuple(inst.gt_masks.tensor.shape) == (3, 6, 6)
    assert inst.gt_masks.tensor.dtype == torch.bool
    expected_polygon = np.zeros((6, 6), dtype=bool)
    expected_polygon[0:4, 0:4] = True
    assert inst.gt_masks.tensor[0].tolist() == expected_polygon.tolist()
    assert inst.gt_masks.tensor[1].tolist() == square.astype(bool).tolist()
    assert inst.gt_masks.tensor[2].tolist() == square[:, ::-1].astype(bool).tolist()


def test_annotations_to_instances_mask_errors():
    base = {"bbox": [0.0, 0.0, 4.0, 4.0], "bbox_mode": BoxMode.XYXY_ABS, "category_id": 0}
    with pytest.raises(ValueError) as info:
        detection_utils.annotations_to_instances(
            [dict(base, segmentation=np.zeros((6, 6), dtype=np.uint8))], (6, 6)
        )
    assert str(info.value) == "Failed to use mask_format=='polygon' from the given annotations!"

    with pytest.raises(AssertionError) as info:
        detection_utils.annotations_to_instances(
            [dict(base, segmentation=np.zeros((6, 6, 1), dtype=np.uint8))],
            (6, 6),
            mask_format="bitmask",
        )
    assert str(info.value) == "Expect segmentation of 2 dimensions, got 3."

    with pytest.raises(ValueError) as info:
        detection_utils.annotations_to_instances(
            [dict(base, segmentation="text")], (6, 6), mask_format="bitmask"
        )
    assert str(info.value) == (
        "Cannot convert segmentation of type '<class 'str'>' to BitMasks!"
        "Supported types are: polygons as list[list[float] or ndarray],"
        " COCO-style RLE as a dict, or a binary segmentation mask "
        " in a 2D numpy array of shape HxW."
    )

    with pytest.raises(AssertionError) as info:
        detection_utils.annotations_to_instances(
            [dict(base, segmentation=[[0.0, 0.0, 4.0, 0.0, 4.0, 4.0]])], (6, 6), mask_format="rle"
        )
    assert str(info.value) == "rle"


def test_annotations_to_instances_keypoints():
    annos = [
        {
            "bbox": [0.0, 0.0, 4.0, 4.0],
            "bbox_mode": BoxMode.XYXY_ABS,
            "category_id": 0,
            "keypoints": [[1.0, 2.0, 2.0], [3.0, 4.0, 1.0]],
        },
        {
            "bbox": [0.0, 0.0, 4.0, 4.0],
            "bbox_mode": BoxMode.XYXY_ABS,
            "category_id": 0,
            "keypoints": [[0.0, 0.0, 0.0], [5.0, 6.0, 2.0]],
        },
    ]
    inst = detection_utils.annotations_to_instances(annos, (8, 8))
    assert tuple(inst.gt_keypoints.tensor.shape) == (2, 2, 3)
    assert inst.gt_keypoints.tensor.dtype == torch.float32
    assert inst.gt_keypoints.tensor.tolist() == [
        [[1.0, 2.0, 2.0], [3.0, 4.0, 1.0]],
        [[0.0, 0.0, 0.0], [5.0, 6.0, 2.0]],
    ]


def test_annotations_to_instances_rotated():
    annos = [
        {"bbox": [5.0, 5.0, 20.0, 4.0, 0.0], "category_id": 3},
        {"bbox": [5.0, 5.0, 20.0, 4.0, 45.0], "category_id": 1},
    ]
    inst = detection_utils.annotations_to_instances_rotated(annos, (10, 10))
    assert isinstance(inst, Instances)
    assert inst.image_size == (10, 10)
    assert sorted(inst.get_fields().keys()) == ["gt_boxes", "gt_classes"]
    # the horizontal box is clipped to the image, the rotated one is kept
    np.testing.assert_allclose(
        inst.gt_boxes.tensor.numpy(),
        [[5.0, 5.0, 10.0, 4.0, 0.0], [5.0, 5.0, 20.0, 4.0, 45.0]],
        atol=1e-5,
    )
    assert inst.gt_classes.dtype == torch.int64
    assert inst.gt_classes.tolist() == [3, 1]


def test_annotations_to_instances_rotated_empty():
    inst = detection_utils.annotations_to_instances_rotated([], (10, 10))
    assert len(inst) == 0
    assert tuple(inst.gt_boxes.tensor.shape) == (0, 5)
    assert inst.gt_classes.tolist() == []


# ---------------------------------------------------- filter_empty_instances


def instances_with_boxes_and_masks():
    boxes = Boxes(
        torch.tensor(
            [[0.0, 0.0, 4.0, 4.0], [1.0, 1.0, 1.0, 5.0], [2.0, 2.0, 6.0, 6.0], [0.0, 0.0, 3.0, 3.0]]
        )
    )
    masks = torch.zeros(4, 8, 8, dtype=torch.bool)
    masks[0, 0:4, 0:4] = True
    masks[1, 1:5, 1:2] = True
    masks[3, 0:3, 0:3] = True
    return Instances(
        (8, 8), gt_boxes=boxes, gt_classes=torch.tensor([0, 1, 2, 3]), gt_masks=BitMasks(masks)
    )


def test_filter_empty_instances_by_box_and_mask():
    inst = instances_with_boxes_and_masks()
    out = detection_utils.filter_empty_instances(inst)
    assert isinstance(out, Instances)
    assert out.gt_classes.tolist() == [0, 3]
    assert out.gt_boxes.tensor.tolist() == [[0.0, 0.0, 4.0, 4.0], [0.0, 0.0, 3.0, 3.0]]
    assert len(out.gt_masks) == 2
    # the input is not changed
    assert len(inst) == 4


def test_filter_empty_instances_single_criterion():
    inst = instances_with_boxes_and_masks()
    out = detection_utils.filter_empty_instances(inst, by_mask=False)
    assert out.gt_classes.tolist() == [0, 2, 3]
    out = detection_utils.filter_empty_instances(inst, by_box=False)
    assert out.gt_classes.tolist() == [0, 1, 3]


def test_filter_empty_instances_return_mask():
    inst = instances_with_boxes_and_masks()
    out, keep = detection_utils.filter_empty_instances(inst, return_mask=True)
    assert out.gt_classes.tolist() == [0, 3]
    assert keep.dtype == torch.bool
    assert keep.tolist() == [True, False, False, True]


def test_filter_empty_instances_box_threshold_is_exclusive():
    inst = instances_with_boxes_and_masks()
    out = detection_utils.filter_empty_instances(inst, by_mask=False, box_threshold=3)
    assert out.gt_classes.tolist() == [0, 2]
    out = detection_utils.filter_empty_instances(inst, by_mask=False, box_threshold=2.9)
    assert out.gt_classes.tolist() == [0, 2, 3]
    out = detection_utils.filter_empty_instances(inst, by_mask=False, box_threshold=4)
    assert len(out) == 0


def test_filter_empty_instances_without_masks_and_without_criterion():
    inst = Instances(
        (8, 8),
        gt_boxes=Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0], [1.0, 1.0, 1.0, 5.0]])),
        gt_classes=torch.tensor([7, 8]),
    )
    out = detection_utils.filter_empty_instances(inst)
    assert out.gt_classes.tolist() == [7]
    # no masks and no box criterion: nothing to filter by
    out = detection_utils.filter_empty_instances(inst, by_box=False)
    assert out.gt_classes.tolist() == [7, 8]
    with pytest.raises(AssertionError):
        detection_utils.filter_empty_instances(inst, by_box=False, by_mask=False)


# -------------------------------------------------------- build_augmentation


def test_build_augmentation_test_time_resizes_only():
    cfg = get_cfg()
    cfg.merge_from_list(["INPUT.MIN_SIZE_TEST", 40, "INPUT.MAX_SIZE_TEST", 100])
    augs = detection_utils.build_augmentation(cfg, False)
    assert isinstance(augs, list)
    assert len(augs) == 1
    assert isinstance(augs[0], T.ResizeShortestEdge)
    aug_input = T.AugInput(np.zeros((20, 30, 3), dtype=np.uint8))
    T.AugmentationList(augs)(aug_input)
    assert aug_input.image.shape == (40, 60, 3)
    # the longer side is limited by MAX_SIZE_TEST
    aug_input = T.AugInput(np.zeros((20, 80, 3), dtype=np.uint8))
    T.AugmentationList(augs)(aug_input)
    assert aug_input.image.shape == (25, 100, 3)


def test_build_augmentation_training_adds_flip():
    cfg = get_cfg()
    cfg.merge_from_list(["INPUT.MIN_SIZE_TRAIN", (40,), "INPUT.MAX_SIZE_TRAIN", 100])
    augs = detection_utils.build_augmentation(cfg, True)
    assert len(augs) == 2
    assert isinstance(augs[0], T.ResizeShortestEdge)
    assert isinstance(augs[1], T.RandomFlip)
    assert augs[1].horizontal is True
    assert augs[1].vertical is False

    cfg.merge_from_list(["INPUT.RANDOM_FLIP", "vertical"])
    augs = detection_utils.build_augmentation(cfg, True)
    assert len(augs) == 2
    assert augs[1].horizontal is False
    assert augs[1].vertical is True

    cfg.merge_from_list(["INPUT.RANDOM_FLIP", "none"])
    augs = detection_utils.build_augmentation(cfg, True)
    assert len(augs) == 1
    aug_input = T.AugInput(np.zeros((20, 30, 3), dtype=np.uint8))
    T.AugmentationList(augs)(aug_input)
    assert aug_input.image.shape == (40, 60, 3)


def test_build_augmentation_uses_training_sizes_only_for_training():
    cfg = get_cfg()
    cfg.merge_from_list(
        [
            "INPUT.MIN_SIZE_TRAIN", (40,),
            "INPUT.MAX_SIZE_TRAIN", 100,
            "INPUT.MIN_SIZE_TEST", 60,
            "INPUT.MAX_SIZE_TEST", 200,
            "INPUT.RANDOM_FLIP", "none",
        ]
    )
    shapes = []
    for is_train in (True, False):
        aug_input = T.AugInput(np.zeros((20, 30, 3), dtype=np.uint8))
        T.AugmentationList(detection_utils.build_augmentation(cfg, is_train))(aug_input)
        shapes.append(aug_input.image.shape)
    assert shapes == [(40, 60, 3), (60, 90, 3)]


def test_build_transform_gen_is_the_old_name_of_build_augmentation():
    cfg = get_cfg()
    cfg.merge_from_list(["INPUT.MIN_SIZE_TEST", 40, "INPUT.MAX_SIZE_TEST", 100])
    augs = detection_utils.build_transform_gen(cfg, False)
    assert len(augs) == 1
    assert isinstance(augs[0], T.ResizeShortestEdge)
    aug_input = T.AugInput(np.zeros((20, 30, 3), dtype=np.uint8))
    T.AugmentationList(augs)(aug_input)
    assert aug_input.image.shape == (40, 60, 3)
    augs = detection_utils.build_transform_gen(cfg, True)
    assert [isinstance(a, T.RandomFlip) for a in augs] == [False, True]


# --------------------------------------------- create_keypoint_hflip_indices


def test_create_keypoint_hflip_indices_from_metadata():
    MetadataCatalog.get("nanolize_dl_kp_a").set(
        keypoint_names=["nose", "left_eye", "right_eye", "left_ear", "tail", "right_ear"],
        keypoint_flip_map=[("left_eye", "right_eye"), ("left_ear", "right_ear")],
    )
    MetadataCatalog.get("nanolize_dl_kp_b").set(
        keypoint_names=["nose", "left_eye", "right_eye", "left_ear", "tail", "right_ear"],
        keypoint_flip_map=[("left_eye", "right_eye"), ("left_ear", "right_ear")],
    )
    assert detection_utils.create_keypoint_hflip_indices("nanolize_dl_kp_a") == [0, 2, 1, 5, 4, 3]
    assert detection_utils.create_keypoint_hflip_indices(
        ["nanolize_dl_kp_a", "nanolize_dl_kp_b"]
    ) == [0, 2, 1, 5, 4, 3]


def test_create_keypoint_hflip_indices_builtin_coco():
    indices = detection_utils.create_keypoint_hflip_indices(["keypoints_coco_2017_train"])
    assert indices == [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def test_create_keypoint_hflip_indices_inconsistent_datasets():
    MetadataCatalog.get("nanolize_dl_kp_c").set(
        keypoint_names=["nose", "left_eye", "right_eye"],
        keypoint_flip_map=[("left_eye", "right_eye")],
    )
    MetadataCatalog.get("nanolize_dl_kp_d").set(
        keypoint_names=["nose", "right_eye", "left_eye"],
        keypoint_flip_map=[("left_eye", "right_eye")],
    )
    with pytest.raises(ValueError) as info:
        detection_utils.create_keypoint_hflip_indices(["nanolize_dl_kp_c", "nanolize_dl_kp_d"])
    assert str(info.value) == "Datasets have different metadata 'keypoint_names'!"


def test_create_keypoint_hflip_indices_without_metadata():
    with pytest.raises(AttributeError):
        detection_utils.create_keypoint_hflip_indices(["nanolize_dl_kp_none"])


def test_transform_and_flip_with_created_indices():
    MetadataCatalog.get("nanolize_dl_kp_e").set(
        keypoint_names=["nose", "left_eye", "right_eye"],
        keypoint_flip_map=[("left_eye", "right_eye")],
    )
    anno = {
        "bbox": np.asarray([10, 10, 200, 300]),
        "bbox_mode": BoxMode.XYXY_ABS,
        "keypoints": [[20.0, 30.0, 2.0], [40.0, 50.0, 2.0], [60.0, 70.0, 1.0]],
    }
    out = detection_utils.transform_instance_annotations(
        copy.deepcopy(anno),
        T.TransformList([T.HFlipTransform(400)]),
        (400, 400),
        keypoint_hflip_indices=detection_utils.create_keypoint_hflip_indices("nanolize_dl_kp_e"),
    )
    assert out["bbox"].tolist() == [200.0, 10.0, 390.0, 300.0]
    assert out["keypoints"].tolist() == [
        [380.0, 30.0, 2.0],
        [340.0, 70.0, 1.0],
        [360.0, 50.0, 2.0],
    ]
