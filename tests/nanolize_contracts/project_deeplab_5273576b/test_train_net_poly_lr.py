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


def last_lr(ws, opts):
    rows = ws.train(labels(), opts)
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize(
    "max_iter, expected",
    [(1, 0.1), (2, 0.05358867312681466), (3, 0.03720410580113015), (5, 0.023492378861760376)],
)
def test_poly_lr_of_last_iteration(workspace, max_iter, expected):
    row = last_lr(workspace, ["SOLVER.MAX_ITER", max_iter])
    last = max_iter - 1
    assert row["iteration"] == last
    assert row["lr"] == pytest.approx(expected, rel=1e-9)
    assert row["lr"] == pytest.approx(0.1 * math.pow(1.0 - last / max_iter, 0.9), rel=1e-9)


def test_poly_lr_power_option(workspace):
    row = last_lr(workspace, ["SOLVER.MAX_ITER", 4, "SOLVER.POLY_LR_POWER", 2.0])
    assert row["iteration"] == 3
    assert row["lr"] == pytest.approx(0.00625, rel=1e-9)


def test_poly_lr_constant_ending_replaces_smaller_factor(workspace):
    # (1 - 3/4) ** 0.9 = 0.287... is below the ending 0.5: the rate is 0.1 * 0.5.
    row = last_lr(workspace, ["SOLVER.MAX_ITER", 4, "SOLVER.POLY_LR_CONSTANT_ENDING", 0.5])
    assert row["lr"] == pytest.approx(0.05, rel=1e-9)


def test_poly_lr_constant_ending_keeps_larger_factor(workspace):
    # (1 - 3/4) ** 0.9 = 0.287... is above the ending 0.2: the poly rate stays.
    row = last_lr(workspace, ["SOLVER.MAX_ITER", 4, "SOLVER.POLY_LR_CONSTANT_ENDING", 0.2])
    assert row["lr"] == pytest.approx(0.028717458874925877, rel=1e-9)


def test_poly_lr_linear_warmup(workspace):
    opts = ["SOLVER.MAX_ITER", 3, "SOLVER.WARMUP_ITERS", 10, "SOLVER.WARMUP_FACTOR", 0.5]
    row = last_lr(workspace, opts)
    # iteration 2 of 10 warmup iterations: factor 0.5 * (1 - 0.2) + 0.2 = 0.6
    assert row["lr"] == pytest.approx(0.1 * 0.6 * math.pow(1.0 / 3.0, 0.9), rel=1e-9)
    assert row["lr"] == pytest.approx(0.02232246348067809, rel=1e-9)


def test_poly_lr_constant_ending_not_used_during_warmup(workspace):
    opts = ["SOLVER.MAX_ITER", 4, "SOLVER.WARMUP_ITERS", 10, "SOLVER.WARMUP_FACTOR", 0.5]
    row = last_lr(workspace, opts + ["SOLVER.POLY_LR_CONSTANT_ENDING", 0.5])
    # iteration 3 of 10 warmup iterations: factor 0.5 * (1 - 0.3) + 0.3 = 0.65
    assert row["lr"] == pytest.approx(0.1 * 0.65 * math.pow(0.25, 0.9), rel=1e-9)


def test_poly_lr_recorded_every_twenty_iterations(workspace):
    rows = workspace.train(labels(), ["SOLVER.MAX_ITER", 21])
    assert [row["iteration"] for row in rows] == [19, 20]
    assert rows[0]["lr"] == pytest.approx(0.1 * math.pow(1.0 - 19.0 / 21.0, 0.9), rel=1e-9)
    assert rows[1]["lr"] == pytest.approx(0.1 * math.pow(1.0 - 20.0 / 21.0, 0.9), rel=1e-9)
    assert rows[0]["lr"] == pytest.approx(0.012048, rel=1e-3)
    assert rows[1]["lr"] == pytest.approx(0.0064566, rel=1e-3)


def test_other_scheduler_name_gives_that_schedule(workspace):
    opts = ["SOLVER.LR_SCHEDULER_NAME", "WarmupMultiStepLR", "SOLVER.STEPS", "(2,)"]
    row = last_lr(workspace, opts + ["SOLVER.MAX_ITER", 3, "SOLVER.GAMMA", 0.5])
    assert row["iteration"] == 2
    assert row["lr"] == pytest.approx(0.05, rel=1e-9)
