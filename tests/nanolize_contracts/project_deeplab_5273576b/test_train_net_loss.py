# Tests of the program projects/DeepLab/train_net.py, run as a user runs it.
import contextlib
import io
import json
import math
import os
import runpy
import sys
import numpy as np
import pytest
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog

PROGRAM = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "projects",
    "DeepLab",
    "train_net.py",
)

CONFIG = """VERSION: 2
MODEL:
  META_ARCHITECTURE: "SemanticSegmentor"
  DEVICE: "cpu"
  WEIGHTS: ""
  PIXEL_MEAN: [0.0, 0.0, 0.0]
  PIXEL_STD: [1.0, 1.0, 1.0]
  BACKBONE:
    NAME: "build_resnet_deeplab_backbone"
    FREEZE_AT: 0
  RESNETS:
    DEPTH: 50
    NORM: "BN"
    OUT_FEATURES: ["res2", "res5"]
    RES5_DILATION: 2
    STEM_OUT_CHANNELS: 8
    RES2_OUT_CHANNELS: 16
    WIDTH_PER_GROUP: 4
  SEM_SEG_HEAD:
    NAME: "DeepLabV3PlusHead"
    IN_FEATURES: ["res2", "res5"]
    PROJECT_CHANNELS: [4]
    ASPP_CHANNELS: 8
    CONVS_DIM: 8
    COMMON_STRIDE: 4
    NUM_CLASSES: 3
    NORM: "BN"
DATASETS:
  TRAIN: ("DATASET_NAME",)
  TEST: ("DATASET_NAME",)
SOLVER:
  BASE_LR: 0.1
  MAX_ITER: 1
  IMS_PER_BATCH: 1
  LR_SCHEDULER_NAME: "WarmupPolyLR"
  WARMUP_ITERS: 0
INPUT:
  MIN_SIZE_TRAIN: (32,)
  MAX_SIZE_TRAIN: 32
  MIN_SIZE_TEST: 32
  MAX_SIZE_TEST: 32
DATALOADER:
  NUM_WORKERS: 0
SEED: 7
"""

# Options that turn the DeepLabV3+ config above into a DeepLabV3 one.
V3_HEAD = [
    "MODEL.SEM_SEG_HEAD.NAME",
    "DeepLabV3Head",
    "MODEL.SEM_SEG_HEAD.IN_FEATURES",
    "('res5',)",
    "MODEL.RESNETS.OUT_FEATURES",
    "('res5',)",
    "MODEL.SEM_SEG_HEAD.COMMON_STRIDE",
    "16",
]


def run_program(argv):
    """Run train_net.py as a program; return what it wrote to stdout."""
    out = io.StringIO()
    old_argv = sys.argv
    sys.argv = [PROGRAM] + [str(a) for a in argv]
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(PROGRAM, run_name="__main__")
    finally:
        sys.argv = old_argv
    return out.getvalue()


def labels(valid_rows=32, valid_cols=32, value=1):
    """A 32x32 label map: `value` in the top-left block, 255 (ignored) elsewhere."""
    gt = np.full((32, 32), 255, dtype=np.uint8)
    gt[:valid_rows, :valid_cols] = value
    return gt


class Workspace:
    """A one-image semantic segmentation dataset and a config file in tmp_path.

    The image is all zeros and the config normalizes with mean 0, so every
    feature the network computes is zero, the logits equal the zero-initialized
    bias of the predictor, and losses do not depend on the random weights.
    """

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.name = "deeplab_leaf_" + tmp_path.name
        self.output_dir = str(tmp_path / "output")
        self.config_file = str(tmp_path / "config.yaml")
        self.registered = False

    def prepare(self, gt, evaluator_type="sem_seg"):
        image_file = str(self.tmp_path / "image.png")
        gt_file = str(self.tmp_path / "gt.png")
        height, width = gt.shape
        Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8)).save(image_file)
        Image.fromarray(gt).save(gt_file)
        records = [
            {
                "file_name": image_file,
                "sem_seg_file_name": gt_file,
                "height": height,
                "width": width,
                "image_id": 0,
            }
        ]
        DatasetCatalog.register(self.name, lambda: records)
        self.registered = True
        MetadataCatalog.get(self.name).set(
            evaluator_type=evaluator_type, stuff_classes=["a", "b", "c"], ignore_label=255
        )
        with open(self.config_file, "w", encoding="utf-8", newline="\n") as f:
            f.write(CONFIG.replace("DATASET_NAME", self.name))

    def run(self, opts=(), flags=()):
        argv = ["--config-file", self.config_file] + list(flags)
        return run_program(argv + ["OUTPUT_DIR", self.output_dir] + list(opts))

    def metrics(self):
        with open(os.path.join(self.output_dir, "metrics.json"), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def train(self, gt, opts=()):
        """Train on `gt` and return the rows of metrics.json that hold training metrics."""
        self.prepare(gt)
        self.run(opts)
        return [row for row in self.metrics() if "total_loss" in row]

    def cleanup(self):
        if self.registered:
            DatasetCatalog.remove(self.name)
            MetadataCatalog.remove(self.name)


@pytest.fixture
def workspace(tmp_path):
    ws = Workspace(tmp_path)
    yield ws
    ws.cleanup()


LN3 = math.log(3.0)


def first_loss(ws, gt, opts=()):
    rows = ws.train(gt, opts)
    assert len(rows) == 1
    assert rows[0]["iteration"] == 0
    return rows[0]["total_loss"]


def test_default_loss_is_hard_pixel_mining_over_top_fifth(workspace):
    # 64 labelled pixels of 1024: the top int(0.2 * 1024) = 204 pixel losses
    # are 64 times ln(3) and 140 zeros of ignored pixels.
    loss = first_loss(workspace, labels(8, 8))
    assert loss == pytest.approx(64 * LN3 / 204, rel=1e-5)
    assert loss == pytest.approx(0.34466268, rel=1e-5)


def test_hard_pixel_mining_with_more_labelled_pixels_than_top_fifth(workspace):
    # 256 labelled pixels: the 204 hardest all have the loss ln(3).
    opts = ["MODEL.SEM_SEG_HEAD.LOSS_TYPE", "hard_pixel_mining"]
    assert first_loss(workspace, labels(16, 16), opts) == pytest.approx(LN3, rel=1e-5)


def test_cross_entropy_averages_over_labelled_pixels(workspace):
    opts = ["MODEL.SEM_SEG_HEAD.LOSS_TYPE", "cross_entropy"]
    assert first_loss(workspace, labels(8, 8), opts) == pytest.approx(LN3, rel=1e-5)


def test_loss_weight_scales_loss(workspace):
    opts = ["MODEL.SEM_SEG_HEAD.LOSS_WEIGHT", 2.5]
    assert first_loss(workspace, labels(8, 8), opts) == pytest.approx(
        2.5 * 64 * LN3 / 204, rel=1e-5
    )


def test_hard_pixel_mining_of_ignored_pixels_only_is_zero(workspace):
    assert first_loss(workspace, labels(0, 0)) == 0.0


def test_cross_entropy_of_ignored_pixels_only_stops_training(workspace):
    workspace.prepare(labels(0, 0))
    with pytest.raises(FloatingPointError, match="loss_sem_seg"):
        workspace.run(["MODEL.SEM_SEG_HEAD.LOSS_TYPE", "cross_entropy"])


def test_deeplab_v3_head_hard_pixel_mining(workspace):
    loss = first_loss(workspace, labels(8, 8), V3_HEAD)
    assert loss == pytest.approx(64 * LN3 / 204, rel=1e-5)


def test_deeplab_v3_head_cross_entropy_and_loss_weight(workspace):
    opts = V3_HEAD + ["MODEL.SEM_SEG_HEAD.LOSS_TYPE", "cross_entropy"]
    loss = first_loss(workspace, labels(8, 8), opts + ["MODEL.SEM_SEG_HEAD.LOSS_WEIGHT", 0.5])
    assert loss == pytest.approx(0.5 * LN3, rel=1e-5)


@pytest.mark.parametrize("head_opts", [[], V3_HEAD], ids=["v3plus", "v3"])
def test_unexpected_loss_type_is_rejected(workspace, head_opts):
    workspace.prepare(labels(8, 8))
    with pytest.raises(ValueError, match="Unexpected loss type: focal"):
        workspace.run(head_opts + ["MODEL.SEM_SEG_HEAD.LOSS_TYPE", "focal"])
    assert not os.path.exists(os.path.join(workspace.output_dir, "metrics.json"))


@pytest.mark.parametrize("max_iter, expected", [(2, 0.34139912), (3, 0.33813554), (5, 0.32818320)])
def test_loss_after_poly_lr_steps(workspace, max_iter, expected):
    # Only the predictor's bias moves the logits here, by the poly learning rate.
    rows = workspace.train(labels(8, 8), ["SOLVER.MAX_ITER", max_iter])
    assert len(rows) == 1
    assert rows[0]["iteration"] == max_iter - 1
    assert rows[0]["total_loss"] == pytest.approx(expected, rel=1e-4)
