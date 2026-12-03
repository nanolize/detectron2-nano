"""PointRend instance segmentation, tested by running projects/PointRend/train_net.py."""
import contextlib
import io
import json
import math
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances

ROOT = Path(__file__).resolve().parents[3]
PROGRAM = str(ROOT / "projects" / "PointRend" / "train_net.py")
CONFIG = str(
    ROOT
    / "projects"
    / "PointRend"
    / "configs"
    / "InstanceSegmentation"
    / "pointrend_rcnn_R_50_FPN_1x_coco.yaml"
)
HEIGHT, WIDTH = 64, 96
CATEGORY_ID = 3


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


def small_model_opts(output_dir):
    return [
        "MODEL.WEIGHTS", "",
        "MODEL.DEVICE", "cpu",
        "OUTPUT_DIR", str(output_dir),
        "DATALOADER.NUM_WORKERS", "0",
        "MODEL.RESNETS.DEPTH", "18",
        "MODEL.RESNETS.RES2_OUT_CHANNELS", "64",
        "MODEL.ROI_HEADS.NUM_CLASSES", "1",
        "MODEL.POINT_HEAD.NUM_CLASSES", "1",
        "MODEL.ROI_BOX_HEAD.FC_DIM", "32",
        "MODEL.ROI_MASK_HEAD.FC_DIM", "32",
        "SEED", "3",
    ]


def train_opts(dataset, output_dir, max_iter=1):
    return small_model_opts(output_dir) + [
        "DATASETS.TRAIN", "('%s',)" % dataset,
        "DATASETS.TEST", "()",
        "INPUT.MIN_SIZE_TRAIN", "(64,)",
        "INPUT.MAX_SIZE_TRAIN", "96",
        "SOLVER.IMS_PER_BATCH", "1",
        "SOLVER.MAX_ITER", str(max_iter),
        "MODEL.RPN.PRE_NMS_TOPK_TRAIN", "200",
        "MODEL.RPN.POST_NMS_TOPK_TRAIN", "50",
        "MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE", "16",
    ]


def eval_opts(dataset, output_dir, detections=5):
    return small_model_opts(output_dir) + [
        "DATASETS.TEST", "('%s',)" % dataset,
        "INPUT.MIN_SIZE_TEST", "64",
        "INPUT.MAX_SIZE_TEST", "96",
        "MODEL.ROI_HEADS.SCORE_THRESH_TEST", "0.0",
        "TEST.DETECTIONS_PER_IMAGE", str(detections),
    ]


def read_metrics(output_dir):
    with open(os.path.join(str(output_dir), "metrics.json"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_yaml(output_dir):
    with open(os.path.join(str(output_dir), "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def tiny_coco(tmp_path):
    """One 64x96 image with one rectangular instance, registered as a COCO-style dataset."""
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    rng = np.random.RandomState(0)
    image = rng.randint(0, 255, (HEIGHT, WIDTH, 3)).astype(np.uint8)
    image[10:40, 10:50] = 255
    Image.fromarray(image).save(str(image_dir / "a.png"))
    coco = {
        "images": [{"id": 7, "file_name": "a.png", "height": HEIGHT, "width": WIDTH}],
        "annotations": [
            {
                "id": 1,
                "image_id": 7,
                "category_id": CATEGORY_ID,
                "bbox": [10, 10, 40, 30],
                "area": 1200,
                "iscrowd": 0,
                "segmentation": [[10, 10, 50, 10, 50, 40, 10, 40]],
            }
        ],
        "categories": [{"id": CATEGORY_ID, "name": "thing"}],
    }
    json_file = tmp_path / "annotations.json"
    json_file.write_text(json.dumps(coco), encoding="utf-8")
    name = "pointrend_tiny_" + tmp_path.name.replace("-", "_")
    register_coco_instances(name, {}, str(json_file), str(image_dir))
    yield name
    DatasetCatalog.remove(name)
    MetadataCatalog.remove(name)


def test_help_prints_usage_and_exits_zero():
    out, code = run_program(["--help"])
    assert code == 0
    assert "--config-file" in out
    assert "--eval-only" in out
    assert "--resume" in out


def test_unknown_point_head_option_is_rejected(tmp_path):
    with pytest.raises(AssertionError) as info:
        run_program(
            ["--config-file", CONFIG, "OUTPUT_DIR", tmp_path / "out", "MODEL.POINT_HEAD.BOGUS", "1"]
        )
    assert "MODEL.POINT_HEAD.BOGUS" in str(info.value)
    # the program fails before it sets anything up
    assert not (tmp_path / "out").exists()


def test_command_line_args_are_printed_and_pointrend_config_is_saved(tmp_path):
    out_dir = tmp_path / "out"
    out, code = run_program(
        ["--config-file", CONFIG, "--eval-only"]
        + small_model_opts(out_dir)
        + ["DATASETS.TEST", "()"]
    )
    assert code is None
    first = out.splitlines()[0]
    assert first.startswith("Command Line Args: Namespace(")
    assert "eval_only=True" in first
    assert "config_file=%r" % CONFIG in first

    cfg = read_yaml(out_dir)
    # defaults that the PointRend config adds
    assert cfg["INPUT"]["COLOR_AUG_SSD"] is False
    assert cfg["INPUT"]["CROP"]["SINGLE_CATEGORY_MAX_AREA"] == 1.0
    point_head = cfg["MODEL"]["POINT_HEAD"]
    assert point_head == {
        "CLS_AGNOSTIC_MASK": False,
        "COARSE_PRED_EACH_LAYER": True,
        "COARSE_SEM_SEG_HEAD_NAME": "SemSegFPNHead",
        "FC_DIM": 256,
        "IMPORTANCE_SAMPLE_RATIO": 0.75,
        "IN_FEATURES": ["p2"],
        "NAME": "StandardPointHead",
        "NUM_CLASSES": 1,  # from the command line
        "NUM_FC": 3,
        "OVERSAMPLE_RATIO": 3,
        "SUBDIVISION_NUM_POINTS": 784,
        "SUBDIVISION_STEPS": 5,
        "TRAIN_NUM_POINTS": 196,
    }
    assert cfg["MODEL"]["IMPLICIT_POINTREND"] == {
        "IMAGE_FEATURE_ENABLED": True,
        "PARAMS_L2_REGULARIZER": 1e-05,
        "POS_ENC_ENABLED": True,
    }
    # values of the PointRend instance segmentation config file
    mask_head = cfg["MODEL"]["ROI_MASK_HEAD"]
    assert mask_head["NAME"] == "PointRendMaskHead"
    assert mask_head["POINT_HEAD_ON"] is True
    assert mask_head["POOLER_TYPE"] == ""
    assert mask_head["OUTPUT_SIDE_RESOLUTION"] == 7
    assert mask_head["NUM_FC"] == 2
    assert mask_head["IN_FEATURES"] == ["p2"]
    assert mask_head["FC_DIM"] == 32  # from the command line
    assert cfg["MODEL"]["ROI_BOX_HEAD"]["TRAIN_ON_PRED_BOXES"] is True
    assert cfg["MODEL"]["MASK_ON"] is True
    assert cfg["INPUT"]["MASK_FORMAT"] == "bitmask"
    # no dataset to test on: nothing is evaluated
    assert not (out_dir / "inference").exists()


def test_eval_only_writes_instance_predictions_at_image_resolution(tiny_coco, tmp_path):
    out_dir = tmp_path / "out"
    out, code = run_program(
        ["--config-file", CONFIG, "--eval-only"] + eval_opts(tiny_coco, out_dir, detections=5)
    )
    assert code is None
    with open(str(out_dir / "inference" / "coco_instances_results.json"), encoding="utf-8") as f:
        results = json.load(f)
    assert 1 <= len(results) <= 5
    for result in results:
        assert result["image_id"] == 7
        assert result["category_id"] == CATEGORY_ID
        assert 0.0 < result["score"] <= 1.0
        x, y, w, h = result["bbox"]
        assert x >= 0 and y >= 0 and w >= 0 and h >= 0
        assert x + w <= WIDTH + 1e-3 and y + h <= HEIGHT + 1e-3
        # a mask of the whole image, not of the box
        assert result["segmentation"]["size"] == [HEIGHT, WIDTH]
        assert isinstance(result["segmentation"]["counts"], str)
        assert result["segmentation"]["counts"]
    assert (out_dir / "inference" / "instances_predictions.pth").is_file()
    # both tasks are evaluated and reported
    assert "copypaste: Task: bbox" in out
    assert "copypaste: Task: segm" in out
    assert out.count("copypaste: AP,AP50,AP75,APs,APm,APl") == 2


def test_eval_only_respects_detection_limit(tiny_coco, tmp_path):
    out_dir = tmp_path / "out"
    run_program(
        ["--config-file", CONFIG, "--eval-only"] + eval_opts(tiny_coco, out_dir, detections=1)
    )
    with open(str(out_dir / "inference" / "coco_instances_results.json"), encoding="utf-8") as f:
        results = json.load(f)
    assert len(results) == 1
    assert results[0]["segmentation"]["size"] == [HEIGHT, WIDTH]


def test_dataset_with_unknown_evaluator_type_is_not_evaluated(tiny_coco, tmp_path):
    name = tiny_coco + "_odd"
    dicts = DatasetCatalog.get(tiny_coco)
    DatasetCatalog.register(name, lambda: dicts)
    MetadataCatalog.get(name).set(evaluator_type="no_such_type", thing_classes=["thing"])
    out_dir = tmp_path / "out"
    try:
        out, code = run_program(
            ["--config-file", CONFIG, "--eval-only"] + eval_opts(name, out_dir)
        )
    finally:
        DatasetCatalog.remove(name)
        MetadataCatalog.remove(name)
    assert code is None
    assert "No evaluator found" in out
    assert "copypaste" not in out
    assert not (out_dir / "inference").exists()


def test_training_reports_point_losses_and_resumes(tiny_coco, tmp_path):
    out_dir = tmp_path / "out"
    num_points = 5
    extra = ["MODEL.POINT_HEAD.TRAIN_NUM_POINTS", str(num_points)]
    out, code = run_program(["--config-file", CONFIG] + train_opts(tiny_coco, out_dir, 1) + extra)
    assert code is None
    metrics = read_metrics(out_dir)
    assert len(metrics) == 1
    first = metrics[0]
    assert first["iteration"] == 0
    losses = [
        "loss_cls",
        "loss_box_reg",
        "loss_mask",
        "loss_mask_point",
        "loss_rpn_cls",
        "loss_rpn_loc",
    ]
    for key in losses:
        assert math.isfinite(first[key]), key
        assert first[key] >= 0.0, key
    assert first["loss_mask_point"] > 0.0
    assert first["total_loss"] == pytest.approx(sum(first[k] for k in losses), rel=1e-4)
    # the accuracy over the sampled points: TRAIN_NUM_POINTS points for each foreground box
    num_fg = first["roi_head/num_fg_samples"]
    assert num_fg >= 1
    assert 0.0 <= first["point/accuracy"] <= 1.0
    correct = first["point/accuracy"] * num_fg * num_points
    assert correct == pytest.approx(round(correct), abs=1e-6)
    assert (out_dir / "model_final.pth").is_file()
    assert (out_dir / "last_checkpoint").read_text(encoding="utf-8") == "model_final.pth"

    # a second run with --resume goes on after the first one
    out, code = run_program(
        ["--config-file", CONFIG, "--resume"] + train_opts(tiny_coco, out_dir, 2) + extra
    )
    assert code is None
    metrics = read_metrics(out_dir)
    assert [m["iteration"] for m in metrics] == [0, 1]
    assert metrics[0] == first
    assert math.isfinite(metrics[1]["loss_mask_point"])
