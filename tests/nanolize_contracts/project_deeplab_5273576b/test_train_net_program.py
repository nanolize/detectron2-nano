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
import torch
import yaml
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


def test_help_lists_options_and_exits_zero():
    out = io.StringIO()
    old_argv = sys.argv
    sys.argv = [PROGRAM, "--help"]
    try:
        with contextlib.redirect_stdout(out), pytest.raises(SystemExit) as info:
            runpy.run_path(PROGRAM, run_name="__main__")
    finally:
        sys.argv = old_argv
    assert info.value.code == 0
    text = out.getvalue()
    for option in ("--config-file", "--resume", "--eval-only", "--num-gpus", "opts"):
        assert option in text


def test_missing_config_file_is_rejected(tmp_path):
    missing = str(tmp_path / "missing.yaml")
    with pytest.raises(AssertionError, match="missing.yaml' does not exist"):
        run_program(["--config-file", missing, "OUTPUT_DIR", str(tmp_path / "output")])
    assert not os.path.exists(str(tmp_path / "output"))


def test_training_prints_arguments_and_writes_output(workspace):
    workspace.prepare(labels())
    out = workspace.run(["SOLVER.MAX_ITER", 2])
    first_line = out.splitlines()[0]
    assert first_line.startswith("Command Line Args: Namespace(")
    assert "eval_only=False" in first_line
    assert "config_file=" + repr(workspace.config_file) in first_line
    written = set(os.listdir(workspace.output_dir))
    assert {"config.yaml", "log.txt", "metrics.json", "model_final.pth", "inference"} <= written
    inference = set(os.listdir(os.path.join(workspace.output_dir, "inference")))
    assert {"sem_seg_evaluation.pth", "sem_seg_predictions.json"} <= inference
    rows = workspace.metrics()
    assert rows[0]["iteration"] == 1
    assert rows[-1]["sem_seg/mIoU"] == pytest.approx(100.0)
    assert rows[-1]["sem_seg/IoU-b"] == pytest.approx(100.0)
    assert rows[-1]["sem_seg/pACC"] == pytest.approx(100.0)


def test_written_config_holds_deeplab_defaults(workspace):
    workspace.prepare(labels())
    workspace.run()
    with open(os.path.join(workspace.output_dir, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["INPUT"]["CROP"]["SINGLE_CATEGORY_MAX_AREA"] == 1.0
    assert cfg["SOLVER"]["POLY_LR_POWER"] == 0.9
    assert cfg["SOLVER"]["POLY_LR_CONSTANT_ENDING"] == 0.0
    head = cfg["MODEL"]["SEM_SEG_HEAD"]
    assert head["LOSS_TYPE"] == "hard_pixel_mining"
    assert list(head["PROJECT_FEATURES"]) == ["res2"]
    assert list(head["ASPP_DILATIONS"]) == [6, 12, 18]
    assert head["ASPP_DROPOUT"] == 0.1
    assert head["USE_DEPTHWISE_SEPARABLE_CONV"] is False
    resnets = cfg["MODEL"]["RESNETS"]
    assert resnets["RES4_DILATION"] == 1
    assert list(resnets["RES5_MULTI_GRID"]) == [1, 2, 4]
    assert resnets["STEM_TYPE"] == "deeplab"
    # values of the config file and of the command line are kept
    assert head["ASPP_CHANNELS"] == 8
    assert list(head["PROJECT_CHANNELS"]) == [4]
    assert cfg["OUTPUT_DIR"] == workspace.output_dir


def test_train_then_eval_only_from_checkpoint(workspace, tmp_path):
    # Three quarters of the image are class "c": cross entropy moves the bias
    # towards it, and every pixel is then predicted as "c".
    gt = labels(32, 24, value=2)
    gt[:, 24:] = 0
    workspace.prepare(gt)
    opts = ["MODEL.SEM_SEG_HEAD.LOSS_TYPE", "cross_entropy"]
    workspace.run(opts + ["SOLVER.MAX_ITER", 3])
    trained = workspace.metrics()[-1]
    assert trained["sem_seg/mIoU"] == pytest.approx(37.5)
    assert trained["sem_seg/fwIoU"] == pytest.approx(56.25)
    assert trained["sem_seg/pACC"] == pytest.approx(75.0)
    assert trained["sem_seg/IoU-c"] == pytest.approx(75.0)
    assert trained["sem_seg/IoU-a"] == pytest.approx(0.0)

    weights = os.path.join(workspace.output_dir, "model_final.pth")
    eval_dir = str(tmp_path / "eval_output")
    out = workspace.run(opts + ["MODEL.WEIGHTS", weights, "OUTPUT_DIR", eval_dir], ["--eval-only"])
    assert "eval_only=True" in out.splitlines()[0]
    assert not os.path.exists(os.path.join(eval_dir, "metrics.json"))
    assert not os.path.exists(os.path.join(eval_dir, "model_final.pth"))
    results = torch.load(os.path.join(eval_dir, "inference", "sem_seg_evaluation.pth"))
    assert results["mIoU"] == pytest.approx(37.5)
    assert results["fwIoU"] == pytest.approx(56.25)
    assert results["mACC"] == pytest.approx(50.0)
    assert results["pACC"] == pytest.approx(75.0)
    assert results["IoU-c"] == pytest.approx(75.0)
    assert results["ACC-c"] == pytest.approx(100.0)
    assert results["IoU-a"] == pytest.approx(0.0)
    assert math.isnan(results["IoU-b"])


def test_dataset_without_known_evaluator_type_trains_without_results(workspace):
    workspace.prepare(labels(), evaluator_type="coco")
    workspace.run()
    rows = workspace.metrics()
    assert len(rows) == 1
    assert rows[0]["iteration"] == 0
    assert not any(key.startswith("sem_seg") for key in rows[0])
    assert os.path.isfile(os.path.join(workspace.output_dir, "model_final.pth"))


def test_basic_stem_type_trains(workspace):
    rows = workspace.train(labels(8, 8), ["MODEL.RESNETS.STEM_TYPE", "basic"])
    assert rows[0]["total_loss"] == pytest.approx(64 * math.log(3.0) / 204, rel=1e-5)


def test_unknown_stem_type_is_rejected(workspace):
    workspace.prepare(labels())
    with pytest.raises(ValueError, match="Unknown stem type: tiny"):
        workspace.run(["MODEL.RESNETS.STEM_TYPE", "tiny"])


def test_res5_dilation_outside_choices_is_rejected(workspace):
    workspace.prepare(labels())
    with pytest.raises(AssertionError, match="res5_dilation cannot be 3"):
        workspace.run(["MODEL.RESNETS.RES5_DILATION", 3])


CROP = ["INPUT.CROP.ENABLED", "True", "INPUT.CROP.TYPE", "absolute", "INPUT.CROP.SIZE"]


def test_crop_of_training_size_trains(workspace):
    rows = workspace.train(labels(8, 8), CROP + ["(32, 32)"])
    assert rows[0]["total_loss"] == pytest.approx(64 * math.log(3.0) / 204, rel=1e-5)
    assert workspace.metrics()[-1]["sem_seg/mIoU"] == pytest.approx(100.0)


def test_crop_size_not_divisible_by_encoder_stride_is_rejected(workspace):
    workspace.prepare(labels())
    with pytest.raises(ValueError, match="Crop size need to be divisible by encoder stride"):
        workspace.run(CROP + ["(30, 32)"])


def test_crop_size_not_divisible_by_output_stride_is_rejected_by_v3_head(workspace):
    workspace.prepare(labels())
    with pytest.raises(ValueError, match="Crop size need to be divisible by output stride"):
        workspace.run(V3_HEAD + CROP + ["(32, 24)"])
