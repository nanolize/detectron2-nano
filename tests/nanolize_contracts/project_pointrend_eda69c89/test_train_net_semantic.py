"""PointRend semantic segmentation, tested by running projects/PointRend/train_net.py."""
import contextlib
import io
import json
import math
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_util
import pytest
import yaml
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog

ROOT = Path(__file__).resolve().parents[3]
PROGRAM = str(ROOT / "projects" / "PointRend" / "train_net.py")
CONFIG = str(
    ROOT
    / "projects"
    / "PointRend"
    / "configs"
    / "SemanticSegmentation"
    / "pointrend_semantic_R_101_FPN_1x_cityscapes.yaml"
)
HEIGHT, WIDTH = 64, 96
NUM_CLASSES = 3


def run_program(args):
    """Run the program as a user does; return what it printed and the exit code (None: no exit)."""
    out = io.StringIO()
    code = None
    old_argv = sys.argv
    sys.argv = [PROGRAM] + [str(a) for a in args]
    try:
        with contextlib.redirect_stdout(out):
            try:
                runpy.run_path(PROGRAM, run_name="__main__")
            except SystemExit as exc:
                code = exc.code
    finally:
        sys.argv = old_argv
    return out.getvalue(), code


def small_model_opts(output_dir, point_classes=NUM_CLASSES):
    return [
        "MODEL.WEIGHTS", "",
        "MODEL.DEVICE", "cpu",
        "OUTPUT_DIR", str(output_dir),
        "DATALOADER.NUM_WORKERS", "0",
        "MODEL.RESNETS.DEPTH", "18",
        "MODEL.RESNETS.RES2_OUT_CHANNELS", "64",
        "MODEL.SEM_SEG_HEAD.NUM_CLASSES", str(NUM_CLASSES),
        "MODEL.POINT_HEAD.NUM_CLASSES", str(point_classes),
        "SEED", "3",
    ]


def train_opts(dataset, output_dir):
    return small_model_opts(output_dir) + [
        "DATASETS.TRAIN", "('%s',)" % dataset,
        "DATASETS.TEST", "()",
        "INPUT.MIN_SIZE_TRAIN", "(64,)",
        "INPUT.MAX_SIZE_TRAIN", "96",
        "INPUT.CROP.SIZE", "(32, 48)",
        "SOLVER.IMS_PER_BATCH", "1",
        "SOLVER.MAX_ITER", "1",
        "MODEL.POINT_HEAD.TRAIN_NUM_POINTS", "64",
    ]


def read_metrics(output_dir):
    with open(os.path.join(str(output_dir), "metrics.json"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def augmentation_line(out):
    lines = [line for line in out.splitlines() if "Augmentations used in training" in line]
    assert len(lines) == 1
    return lines[0]


@pytest.fixture
def tiny_sem_seg(tmp_path):
    """One 64x96 image whose label map has three vertical bands, registered as a dataset."""
    rng = np.random.RandomState(0)
    image = rng.randint(0, 255, (HEIGHT, WIDTH, 3)).astype(np.uint8)
    labels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    labels[:, 32:64] = 1
    labels[:, 64:] = 2
    Image.fromarray(image).save(str(tmp_path / "image.png"))
    Image.fromarray(labels).save(str(tmp_path / "labels.png"))
    record = {
        "file_name": str(tmp_path / "image.png"),
        "sem_seg_file_name": str(tmp_path / "labels.png"),
        "height": HEIGHT,
        "width": WIDTH,
        "image_id": 0,
    }
    name = "pointrend_sem_" + tmp_path.name.replace("-", "_")
    DatasetCatalog.register(name, lambda: [dict(record)])
    MetadataCatalog.get(name).set(
        evaluator_type="sem_seg", stuff_classes=["a", "b", "c"], ignore_label=255
    )
    yield name
    DatasetCatalog.remove(name)
    MetadataCatalog.remove(name)


def test_training_with_crop_and_color_augmentation_reports_point_loss(tiny_sem_seg, tmp_path):
    out_dir = tmp_path / "out"
    out, code = run_program(["--config-file", CONFIG] + train_opts(tiny_sem_seg, out_dir))
    assert code is None
    with open(str(out_dir / "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # values of the PointRend semantic segmentation config files
    assert cfg["INPUT"]["COLOR_AUG_SSD"] is True
    assert cfg["INPUT"]["CROP"]["ENABLED"] is True
    assert cfg["INPUT"]["CROP"]["SINGLE_CATEGORY_MAX_AREA"] == 0.75
    assert cfg["MODEL"]["META_ARCHITECTURE"] == "SemanticSegmentor"
    assert cfg["MODEL"]["SEM_SEG_HEAD"]["NAME"] == "PointRendSemSegHead"
    point_head = cfg["MODEL"]["POINT_HEAD"]
    assert point_head["COARSE_SEM_SEG_HEAD_NAME"] == "SemSegFPNHead"
    assert point_head["COARSE_PRED_EACH_LAYER"] is False
    assert point_head["SUBDIVISION_STEPS"] == 2
    assert point_head["SUBDIVISION_NUM_POINTS"] == 8192
    assert point_head["TRAIN_NUM_POINTS"] == 64  # from the command line
    assert point_head["NUM_CLASSES"] == NUM_CLASSES

    # the semantic segmentation loader resizes, crops with the category constraint and flips
    line = augmentation_line(out)
    assert "ResizeShortestEdge(short_edge_length=(64,), max_size=96, sample_style='choice')" in line
    assert "RandomCrop_CategoryAreaConstraint(" in line
    assert line.index("ResizeShortestEdge(") < line.index("RandomCrop_CategoryAreaConstraint(")
    assert line.index("RandomCrop_CategoryAreaConstraint(") < line.index("RandomFlip(")

    metrics = read_metrics(out_dir)
    assert len(metrics) == 1
    first = metrics[0]
    assert first["iteration"] == 0
    for key in ("loss_sem_seg", "loss_sem_seg_point"):
        assert math.isfinite(first[key]), key
        assert first[key] > 0.0, key
    assert first["total_loss"] == pytest.approx(
        first["loss_sem_seg"] + first["loss_sem_seg_point"], rel=1e-4
    )
    assert (out_dir / "model_final.pth").is_file()


def test_training_without_crop_uses_no_crop_augmentation(tiny_sem_seg, tmp_path):
    out_dir = tmp_path / "out"
    out, code = run_program(
        ["--config-file", CONFIG]
        + train_opts(tiny_sem_seg, out_dir)
        + ["INPUT.CROP.ENABLED", "False", "INPUT.COLOR_AUG_SSD", "False"]
    )
    assert code is None
    line = augmentation_line(out)
    assert "ResizeShortestEdge(" in line
    assert "RandomFlip(" in line
    assert "RandomCrop" not in line
    first = read_metrics(out_dir)[0]
    assert math.isfinite(first["loss_sem_seg_point"])


def test_color_augmentation_rejects_other_image_formats(tiny_sem_seg, tmp_path):
    fmt = ["INPUT.FORMAT", "YUV-BT.601"]
    with pytest.raises(AssertionError):
        run_program(
            ["--config-file", CONFIG] + train_opts(tiny_sem_seg, tmp_path / "with") + fmt
        )
    assert not (tmp_path / "with" / "metrics.json").exists()


def test_color_augmentation_accepts_rgb(tiny_sem_seg, tmp_path):
    out_dir = tmp_path / "out"
    out, code = run_program(
        ["--config-file", CONFIG] + train_opts(tiny_sem_seg, out_dir) + ["INPUT.FORMAT", "RGB"]
    )
    assert code is None
    assert math.isfinite(read_metrics(out_dir)[0]["loss_sem_seg"])


def test_point_head_classes_must_match_semantic_head(tiny_sem_seg, tmp_path):
    out_dir = tmp_path / "out"
    with pytest.raises(AssertionError):
        run_program(
            ["--config-file", CONFIG, "--eval-only"]
            + small_model_opts(out_dir, point_classes=NUM_CLASSES + 1)
            + ["DATASETS.TEST", "('%s',)" % tiny_sem_seg]
        )
    assert not (out_dir / "inference").exists()


def test_eval_only_predicts_one_class_for_every_pixel(tiny_sem_seg, tmp_path):
    out_dir = tmp_path / "out"
    out, code = run_program(
        ["--config-file", CONFIG, "--eval-only"]
        + small_model_opts(out_dir)
        + [
            "DATASETS.TEST", "('%s',)" % tiny_sem_seg,
            "INPUT.MIN_SIZE_TEST", "64",
            "INPUT.MAX_SIZE_TEST", "96",
            "MODEL.POINT_HEAD.SUBDIVISION_NUM_POINTS", "50",
        ]
    )
    assert code is None
    with open(str(out_dir / "inference" / "sem_seg_predictions.json"), encoding="utf-8") as f:
        predictions = json.load(f)
    assert 1 <= len(predictions) <= NUM_CLASSES
    categories = [p["category_id"] for p in predictions]
    assert len(set(categories)) == len(categories)
    assert set(categories) <= set(range(NUM_CLASSES))
    covered = np.zeros((HEIGHT, WIDTH), dtype=np.int64)
    for prediction in predictions:
        assert prediction["segmentation"]["size"] == [HEIGHT, WIDTH]
        covered += mask_util.decode(prediction["segmentation"]).astype(np.int64)
    # the refined prediction has the size of the image and labels each pixel once
    assert covered.shape == (HEIGHT, WIDTH)
    assert int(covered.min()) == 1
    assert int(covered.max()) == 1
    assert "copypaste: Task: sem_seg" in out
    assert "copypaste: mIoU,fwIoU,mACC,pACC" in out
