"""PanopticDeeplabDatasetMapper: built from arguments and from a config, called on tiny PNG files."""

import copy
import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.data import transforms as T
from detectron2.data.detection_utils import SizeMismatchError

try:
    import panoptic_deeplab  # noqa: F401
except ImportError:
    sys.path.insert(
        0,
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            os.pardir,
            os.pardir,
            os.pardir,
            "projects",
            "Panoptic-DeepLab",
        ),
    )

from panoptic_deeplab.dataset_mapper import PanopticDeeplabDatasetMapper  # noqa: E402

DATASET = "nanolize_pdl_mapper_dataset"


class RecordingGenerator:
    """A panoptic target generator of the user's own: keeps what it was called with."""

    def __init__(self):
        self.calls = []

    def __call__(self, panoptic, segments_info):
        self.calls.append((np.array(panoptic), segments_info))
        return {"sem_seg": torch.as_tensor(np.asarray(panoptic).astype("int64")), "marker": 42}


def write_png(path, array):
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(str(path))
    return str(path)


def small_record(tmp_path):
    """A 4x6 image with a different value in every pixel and a panoptic map with two ids."""
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    ids = np.zeros((4, 6), dtype=np.int64)
    ids[:, 3:] = 300  # 300 = 44 + 256 * 1
    ids[0, 0] = 70000  # 70000 = 112 + 256 * 17 + 65536 * 1
    panoptic = np.stack([ids % 256, ids // 256 % 256, ids // 65536], axis=2)
    record = {
        "file_name": write_png(tmp_path / "image.png", image),
        "pan_seg_file_name": write_png(tmp_path / "panoptic.png", panoptic),
        "image_id": 7,
        "height": 4,
        "width": 6,
        "segments_info": [
            {"id": 0, "category_id": 0, "iscrowd": 0},
            {"id": 300, "category_id": 1, "iscrowd": 0},
        ],
    }
    return record, image, ids


def test_call_reads_image_and_hands_panoptic_ids_to_the_generator(tmp_path):
    record, image, ids = small_record(tmp_path)
    before = copy.deepcopy(record)
    generator = RecordingGenerator()
    mapper = PanopticDeeplabDatasetMapper(
        augmentations=[], image_format="RGB", panoptic_target_generator=generator
    )
    out = mapper(record)

    assert isinstance(out, dict)
    assert sorted(out) == [
        "file_name",
        "height",
        "image",
        "image_id",
        "marker",
        "segments_info",
        "sem_seg",
        "width",
    ]
    assert isinstance(out["image"], torch.Tensor)
    assert out["image"].shape == (3, 4, 6)
    assert out["image"].dtype == torch.uint8
    assert out["image"].tolist() == image.transpose(2, 0, 1).tolist()
    assert out["marker"] == 42
    assert out["sem_seg"].tolist() == ids.tolist()
    assert out["image_id"] == 7
    assert out["file_name"] == record["file_name"]

    assert len(generator.calls) == 1
    panoptic, segments_info = generator.calls[0]
    assert panoptic.shape == (4, 6)
    assert panoptic.tolist() == ids.tolist()
    assert segments_info == record["segments_info"]

    # the caller's dict is left as it was
    assert record == before
    assert "pan_seg_file_name" in record


def test_call_twice_gives_equal_results_and_two_generator_calls(tmp_path):
    record, image, ids = small_record(tmp_path)
    generator = RecordingGenerator()
    mapper = PanopticDeeplabDatasetMapper(
        augmentations=[], image_format="RGB", panoptic_target_generator=generator
    )
    first = mapper(record)
    second = mapper(record)

    assert len(generator.calls) == 2
    assert first["image"].tolist() == second["image"].tolist()
    assert first["sem_seg"].tolist() == second["sem_seg"].tolist()
    assert "pan_seg_file_name" not in first
    assert "pan_seg_file_name" not in second


def test_image_format_bgr_reverses_channels_but_not_the_panoptic_ids(tmp_path):
    record, image, ids = small_record(tmp_path)
    generator = RecordingGenerator()
    mapper = PanopticDeeplabDatasetMapper(
        augmentations=[], image_format="BGR", panoptic_target_generator=generator
    )
    out = mapper(record)

    assert out["image"].tolist() == image[:, :, ::-1].transpose(2, 0, 1).tolist()
    assert generator.calls[0][0].tolist() == ids.tolist()


def test_transforms_are_applied_to_image_and_panoptic_map_alike(tmp_path):
    record, image, ids = small_record(tmp_path)
    generator = RecordingGenerator()
    mapper = PanopticDeeplabDatasetMapper(
        augmentations=[T.HFlipTransform(6), T.CropTransform(1, 0, 4, 3)],
        image_format="RGB",
        panoptic_target_generator=generator,
    )
    out = mapper(record)

    flipped_image = image[:, ::-1][0:3, 1:5]
    flipped_ids = ids[:, ::-1][0:3, 1:5]
    assert out["image"].shape == (3, 3, 4)
    assert out["image"].tolist() == flipped_image.transpose(2, 0, 1).tolist()
    assert generator.calls[0][0].tolist() == flipped_ids.tolist()
    assert out["sem_seg"].tolist() == flipped_ids.tolist()


def test_augmentation_objects_are_accepted_too(tmp_path):
    record, image, ids = small_record(tmp_path)
    generator = RecordingGenerator()
    mapper = PanopticDeeplabDatasetMapper(
        augmentations=[T.RandomFlip(prob=1.0, horizontal=False, vertical=True)],
        image_format="RGB",
        panoptic_target_generator=generator,
    )
    out = mapper(record)

    assert out["image"].tolist() == image[::-1].transpose(2, 0, 1).tolist()
    assert generator.calls[0][0].tolist() == ids[::-1].tolist()


def test_size_that_disagrees_with_the_record_is_refused(tmp_path):
    record, image, ids = small_record(tmp_path)
    record["width"] = 5
    generator = RecordingGenerator()
    mapper = PanopticDeeplabDatasetMapper(
        augmentations=[], image_format="RGB", panoptic_target_generator=generator
    )
    with pytest.raises(SizeMismatchError):
        mapper(record)
    assert generator.calls == []


def test_record_without_panoptic_file_is_refused(tmp_path):
    record, image, ids = small_record(tmp_path)
    del record["pan_seg_file_name"]
    mapper = PanopticDeeplabDatasetMapper(
        augmentations=[], image_format="RGB", panoptic_target_generator=RecordingGenerator()
    )
    with pytest.raises(KeyError):
        mapper(record)


def test_missing_constructor_arguments_are_refused():
    with pytest.raises(TypeError):
        PanopticDeeplabDatasetMapper(augmentations=[], image_format="RGB")


# ---------------------------------------------------------------- built from a config


def make_cfg(crop=False, ignore_crowd=False, ignore_stuff_in_offset=True):
    MetadataCatalog.get(DATASET).set(
        thing_dataset_id_to_contiguous_id={24: 1}, label_divisor=1000, ignore_label=255
    )
    cfg = get_cfg()
    cfg.DATASETS.TRAIN = (DATASET,)
    cfg.INPUT.FORMAT = "RGB"
    cfg.INPUT.MIN_SIZE_TRAIN = (16,)
    cfg.INPUT.MAX_SIZE_TRAIN = 64
    cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING = "choice"
    cfg.INPUT.CROP.ENABLED = crop
    cfg.INPUT.CROP.TYPE = "absolute"
    cfg.INPUT.CROP.SIZE = (8, 12)
    cfg.INPUT.GAUSSIAN_SIGMA = 2
    cfg.INPUT.IGNORE_STUFF_IN_OFFSET = ignore_stuff_in_offset
    cfg.INPUT.SMALL_INSTANCE_AREA = 100
    cfg.INPUT.SMALL_INSTANCE_WEIGHT = 3
    cfg.INPUT.IGNORE_CROWD_IN_SEMANTIC = ignore_crowd
    return cfg


def symmetric_record(tmp_path):
    """8x8, the same under a horizontal flip: an unlabeled top row, a thing block in the middle."""
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[:, :, 0] = 50
    image[:, :, 1] = 100
    image[:, :, 2] = 150
    ids = np.full((8, 8), 1, dtype=np.int64)
    ids[0, :] = 9  # no segment has this id
    ids[2:6, 2:6] = 2
    panoptic = np.stack([ids, np.zeros_like(ids), np.zeros_like(ids)], axis=2)
    return {
        "file_name": write_png(tmp_path / "image.png", image),
        "pan_seg_file_name": write_png(tmp_path / "panoptic.png", panoptic),
        "height": 8,
        "width": 8,
        "segments_info": [
            {"id": 1, "category_id": 0, "iscrowd": 0},
            {"id": 2, "category_id": 1, "iscrowd": 0},
        ],
    }


def test_from_config_resizes_and_generates_panoptic_deeplab_targets(tmp_path):
    mapper = PanopticDeeplabDatasetMapper(make_cfg())
    out = mapper(symmetric_record(tmp_path))

    assert sorted(out) == [
        "center",
        "center_points",
        "center_weights",
        "file_name",
        "height",
        "image",
        "offset",
        "offset_weights",
        "segments_info",
        "sem_seg",
        "sem_seg_weights",
        "width",
    ]
    # the shortest edge is resized from 8 to MIN_SIZE_TRAIN = 16
    assert out["image"].shape == (3, 16, 16)
    assert out["image"].dtype == torch.uint8
    assert out["image"][:, 0, 0].tolist() == [50, 100, 150]
    assert out["image"][0].unique().tolist() == [50]

    thing = torch.zeros(16, 16, dtype=torch.bool)
    thing[4:12, 4:12] = True
    labeled = torch.ones(16, 16, dtype=torch.bool)
    labeled[0:2] = False

    sem_seg = out["sem_seg"]
    assert sem_seg.shape == (16, 16)
    assert sem_seg.dtype == torch.int64
    expected_sem_seg = torch.zeros(16, 16, dtype=torch.int64)
    expected_sem_seg[thing] = 1
    expected_sem_seg[~labeled] = 255
    assert sem_seg.tolist() == expected_sem_seg.tolist()

    # the 64 thing pixels are fewer than SMALL_INSTANCE_AREA = 100
    assert out["sem_seg_weights"].dtype == torch.float32
    assert out["sem_seg_weights"].tolist() == (thing.float() * 2 + 1).tolist()

    assert out["center_weights"].shape == (1, 16, 16)
    assert out["center_weights"][0].tolist() == labeled.float().tolist()
    # stuff is ignored in the offset branch
    assert out["offset_weights"].shape == (1, 16, 16)
    assert out["offset_weights"][0].tolist() == thing.float().tolist()

    # the center of mass (7.5, 7.5) is rounded to the pixel (8, 8)
    assert out["center_points"] == [[7.5, 7.5]]
    ys, xs = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    gaussian = torch.exp(-((xs - 8) ** 2 + (ys - 8) ** 2) / (2 * 2.0**2))
    window = ((xs - 8).abs() <= 7) & ((ys - 8).abs() <= 7)
    center = out["center"]
    assert center.shape == (16, 16)
    assert center.dtype == torch.float32
    assert center[8, 8].item() == 1.0
    assert center[0, 0].item() == 0.0
    assert torch.allclose(center, gaussian * window, atol=1e-6)

    offset = out["offset"]
    assert offset.shape == (2, 16, 16)
    assert offset.dtype == torch.float32
    assert offset[0].tolist() == ((7.5 - ys) * thing).tolist()
    assert offset[1].tolist() == ((7.5 - xs) * thing).tolist()


def test_from_config_offset_weights_cover_stuff_when_it_is_not_ignored(tmp_path):
    mapper = PanopticDeeplabDatasetMapper(make_cfg(ignore_stuff_in_offset=False))
    out = mapper(symmetric_record(tmp_path))

    labeled = torch.ones(16, 16)
    labeled[0:2] = 0.0
    assert out["offset_weights"][0].tolist() == labeled.tolist()


def crowd_record(tmp_path):
    image = np.full((8, 16, 3), 9, dtype=np.uint8)
    panoptic = np.zeros((8, 16, 3), dtype=np.uint8)
    panoptic[:, :, 0] = 5
    return {
        "file_name": write_png(tmp_path / "image.png", image),
        "pan_seg_file_name": write_png(tmp_path / "panoptic.png", panoptic),
        "height": 8,
        "width": 16,
        "segments_info": [{"id": 5, "category_id": 1, "iscrowd": 1}],
    }


def test_from_config_with_crop_enabled_crops_to_the_configured_size(tmp_path):
    mapper = PanopticDeeplabDatasetMapper(make_cfg(crop=True))
    out = mapper(crowd_record(tmp_path))

    # resized to 16x32, then an 8x12 window is cut out
    assert out["image"].shape == (3, 8, 12)
    assert out["image"].unique().tolist() == [9]
    assert out["sem_seg"].shape == (8, 12)
    # a crowd segment keeps its class but is ignored by the instance branches
    assert out["sem_seg"].unique().tolist() == [1]
    assert out["center_weights"].shape == (1, 8, 12)
    assert out["center_weights"].unique().tolist() == [0.0]
    assert out["offset_weights"].unique().tolist() == [0.0]
    # a thing class still gets a center: the 96 pixels are a small instance
    assert out["center_points"] == [[3.5, 5.5]]
    assert out["sem_seg_weights"].unique().tolist() == [3.0]
    assert out["center"].max().item() == 1.0
    assert out["center"][4, 6].item() == 1.0


def test_from_config_without_crop_keeps_the_resized_size(tmp_path):
    mapper = PanopticDeeplabDatasetMapper(make_cfg(crop=False))
    out = mapper(crowd_record(tmp_path))

    assert out["image"].shape == (3, 16, 32)
    assert out["sem_seg"].shape == (16, 32)
    assert out["sem_seg_weights"].unique().tolist() == [1.0]  # 512 pixels: not a small instance


def test_from_config_ignore_crowd_in_semantic_marks_crowd_as_ignored(tmp_path):
    mapper = PanopticDeeplabDatasetMapper(make_cfg(ignore_crowd=True))
    out = mapper(crowd_record(tmp_path))

    assert out["sem_seg"].unique().tolist() == [255]
    assert out["center_weights"].unique().tolist() == [0.0]


def test_from_config_returns_the_constructor_arguments():
    arguments = PanopticDeeplabDatasetMapper.from_config(make_cfg(crop=True))

    assert sorted(arguments) == ["augmentations", "image_format", "panoptic_target_generator"]
    assert arguments["image_format"] == "RGB"
    assert callable(arguments["panoptic_target_generator"])
    kinds = [type(a).__name__ for a in arguments["augmentations"]]
    assert kinds == ["ResizeShortestEdge", "RandomCrop", "RandomFlip"]
    without_crop = PanopticDeeplabDatasetMapper.from_config(make_cfg(crop=False))
    assert [type(a).__name__ for a in without_crop["augmentations"]] == [
        "ResizeShortestEdge",
        "RandomFlip",
    ]
    for augmentation in arguments["augmentations"]:
        assert isinstance(augmentation, T.Augmentation)
