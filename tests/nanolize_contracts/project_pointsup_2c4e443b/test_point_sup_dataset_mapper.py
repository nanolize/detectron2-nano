"""PointSupDatasetMapper of projects/PointSup, through point_sup.dataset_mapper."""
import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image


def find_project_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    for start in (here, os.getcwd()):
        cur = start
        while True:
            cand = os.path.join(cur, "projects", "PointSup")
            if os.path.isdir(cand):
                return cand
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    raise RuntimeError("projects/PointSup not found")


PROJECT_DIR = find_project_dir()
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import detectron2.data.transforms as T  # noqa: E402
from detectron2.config import CfgNode, get_cfg  # noqa: E402
from detectron2.data.detection_utils import SizeMismatchError  # noqa: E402
from point_sup.dataset_mapper import PointSupDatasetMapper  # noqa: E402


def write_image(tmp_path):
    # 4 high, 6 wide, RGB
    pixels = (np.arange(4 * 6 * 3) * 3 % 256).astype("uint8").reshape(4, 6, 3)
    path = str(tmp_path / "img.png")
    Image.fromarray(pixels).save(path)
    return path, pixels


def record(path):
    return {
        "file_name": path,
        "height": 4,
        "width": 6,
        "image_id": 17,
        "annotations": [
            {
                "bbox": [1, 1, 3, 2],
                "bbox_mode": 1,
                "category_id": 2,
                "iscrowd": 0,
                "point_coords": [[1, 1], [3, 2]],
                "point_labels": [1, 0],
            }
        ],
    }


def point_sup_cfg(sample_points):
    cfg = get_cfg()
    cfg.INPUT.set_new_allowed(True)
    cfg.merge_from_other_cfg(
        CfgNode({"INPUT": {"POINT_SUP": True, "SAMPLE_POINTS": sample_points}})
    )
    return cfg


def test_inference_returns_image_tensor_and_drops_annotations(tmp_path):
    path, pixels = write_image(tmp_path)
    mapper = PointSupDatasetMapper(False, augmentations=[], image_format="RGB")
    source = record(path)
    out = mapper(source)
    assert sorted(out) == ["file_name", "height", "image", "image_id", "width"]
    assert out["file_name"] == path and out["image_id"] == 17
    assert (out["height"], out["width"]) == (4, 6)
    assert isinstance(out["image"], torch.Tensor)
    assert tuple(out["image"].shape) == (3, 4, 6)
    assert out["image"].dtype == torch.uint8
    assert out["image"].tolist() == pixels.transpose(2, 0, 1).tolist()
    # the input record is not modified
    assert source == record(path)

    bgr = PointSupDatasetMapper(False, augmentations=[], image_format="BGR")(source)
    assert bgr["image"].tolist() == pixels[:, :, ::-1].transpose(2, 0, 1).tolist()


def test_augmentations_are_applied_to_the_image(tmp_path):
    path, pixels = write_image(tmp_path)
    flip = PointSupDatasetMapper(
        False, augmentations=[T.RandomFlip(prob=1.0, horizontal=True)], image_format="RGB"
    )
    out = flip(record(path))
    assert out["image"].tolist() == pixels[:, ::-1].transpose(2, 0, 1).tolist()
    assert (out["height"], out["width"]) == (4, 6)

    resize = PointSupDatasetMapper(False, augmentations=[T.Resize((8, 12))], image_format="RGB")
    out = resize(record(path))
    assert tuple(out["image"].shape) == (3, 8, 12)
    assert "annotations" not in out and "instances" not in out


def test_training_record_without_annotations_gets_image_only(tmp_path):
    path, pixels = write_image(tmp_path)
    mapper = PointSupDatasetMapper(True, augmentations=[], image_format="RGB", sample_points=3)
    source = {"file_name": path, "image_id": 4}
    out = mapper(source)
    assert sorted(out) == ["file_name", "height", "image", "image_id", "width"]
    assert (out["height"], out["width"]) == (4, 6)
    assert out["image"].tolist() == pixels.transpose(2, 0, 1).tolist()
    assert source == {"file_name": path, "image_id": 4}


def test_record_size_that_differs_from_the_image_is_rejected(tmp_path):
    path, _ = write_image(tmp_path)
    mapper = PointSupDatasetMapper(False, augmentations=[], image_format="RGB")
    wrong = record(path)
    wrong["width"] = 7
    with pytest.raises(SizeMismatchError):
        mapper(wrong)


def test_from_config_reads_format_sample_points_and_augmentations():
    cfg = point_sup_cfg(5)
    train = PointSupDatasetMapper.from_config(cfg, True)
    assert sorted(train) == ["augmentations", "image_format", "is_train", "sample_points"]
    assert train["is_train"] is True
    assert train["image_format"] == "BGR"
    assert train["sample_points"] == 5
    assert len(train["augmentations"]) == 2
    assert isinstance(train["augmentations"][0], T.ResizeShortestEdge)
    assert isinstance(train["augmentations"][1], T.RandomFlip)

    test = PointSupDatasetMapper.from_config(point_sup_cfg(0), False)
    assert test["is_train"] is False
    assert test["sample_points"] == 0
    assert len(test["augmentations"]) == 1
    assert isinstance(test["augmentations"][0], T.ResizeShortestEdge)

    default = PointSupDatasetMapper.from_config(cfg)
    assert default["is_train"] is True and len(default["augmentations"]) == 2


def test_from_config_rejects_crop_augmentation_in_training_only():
    cfg = point_sup_cfg(0)
    cfg.merge_from_list(["INPUT.CROP.ENABLED", True])
    with pytest.raises(ValueError) as info:
        PointSupDatasetMapper.from_config(cfg, True)
    assert str(info.value) == "Crop augmentation not supported to point supervision."
    with pytest.raises(ValueError):
        PointSupDatasetMapper(cfg, is_train=True)
    assert PointSupDatasetMapper.from_config(cfg, False)["is_train"] is False


def test_mapper_built_from_config_maps_a_record_for_inference(tmp_path):
    path, _ = write_image(tmp_path)
    cfg = point_sup_cfg(0)
    cfg.merge_from_list(["INPUT.MIN_SIZE_TEST", 8, "INPUT.MAX_SIZE_TEST", 100, "INPUT.FORMAT", "RGB"])
    mapper = PointSupDatasetMapper(cfg, is_train=False)
    out = mapper(record(path))
    # shortest edge 4 -> 8
    assert tuple(out["image"].shape) == (3, 8, 12)
    assert "annotations" not in out and "instances" not in out
