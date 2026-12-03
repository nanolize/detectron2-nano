"""Tests of the program tools/train_net.py, run the way a user runs it."""
import json
import os
import runpy
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

PROGRAM = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "tools",
    "train_net.py",
)

CONFIG = """\
MODEL:
  META_ARCHITECTURE: "RetinaNet"
  DEVICE: "cpu"
  WEIGHTS: ""
  BACKBONE:
    NAME: "build_retinanet_resnet_fpn_backbone"
  RESNETS:
    DEPTH: 18
    RES2_OUT_CHANNELS: 64
    OUT_FEATURES: ["res3", "res4", "res5"]
  FPN:
    IN_FEATURES: ["res3", "res4", "res5"]
    OUT_CHANNELS: 16
  ANCHOR_GENERATOR:
    SIZES: [[16], [32], [64], [128], [256]]
  RETINANET:
    NUM_CLASSES: 1
    NUM_CONVS: 1
INPUT:
  MIN_SIZE_TRAIN: (64,)
  MAX_SIZE_TRAIN: 64
  MIN_SIZE_TEST: 64
  MAX_SIZE_TEST: 64
DATALOADER:
  NUM_WORKERS: 0
SOLVER:
  IMS_PER_BATCH: 2
  BASE_LR: 0.0001
  MAX_ITER: 2
  STEPS: ()
  WARMUP_ITERS: 1
SEED: 7
VERSION: 2
"""


def run_program(argv):
    saved = sys.argv
    sys.argv = [PROGRAM] + [str(a) for a in argv]
    try:
        runpy.run_path(PROGRAM, run_name="__main__")
    finally:
        sys.argv = saved


@pytest.fixture
def tiny_dataset(tmp_path, request):
    """Register a two-image detection dataset; returns a function that sets its evaluator type."""
    name = "train_net_program_" + request.node.name
    records = []
    for i in range(2):
        path = tmp_path / "img{}.png".format(i)
        pixels = np.full((64, 64, 3), 40 + 100 * i, dtype=np.uint8)
        pixels[16:48, 16:48] = 220
        Image.fromarray(pixels).save(str(path))
        records.append(
            {
                "file_name": str(path),
                "height": 64,
                "width": 64,
                "image_id": i,
                "annotations": [
                    {
                        "bbox": [16.0, 16.0, 48.0, 48.0],
                        "bbox_mode": BoxMode.XYXY_ABS,
                        "category_id": 0,
                        "iscrowd": 0,
                    }
                ],
            }
        )
    DatasetCatalog.register(name, lambda: records)
    MetadataCatalog.get(name).set(thing_classes=["square"])
    yield name
    DatasetCatalog.remove(name)
    MetadataCatalog.remove(name)


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "tiny_retinanet.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    return str(path)


def train_args(config_file, out, dataset, *more):
    return [
        "--config-file",
        config_file,
        "OUTPUT_DIR",
        out,
        "DATASETS.TRAIN",
        "('{}',)".format(dataset),
    ] + list(more)


def read_metrics(out):
    text = (out / "metrics.json").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_training_writes_config_metrics_and_final_checkpoint(
    tmp_path, capsys, tiny_dataset, config_file
):
    out = tmp_path / "out"
    run_program(train_args(config_file, out, tiny_dataset, "DATASETS.TEST", "()"))
    stdout = capsys.readouterr().out
    assert "Command Line Args: Namespace(config_file='{}'".format(config_file) in stdout
    assert "eval_only=False" in stdout
    assert "resume=False" in stdout

    saved = get_cfg()
    saved.merge_from_file(str(out / "config.yaml"))
    assert saved.OUTPUT_DIR == str(out)
    assert saved.DATASETS.TRAIN == (tiny_dataset,)
    assert saved.DATASETS.TEST == ()
    assert saved.SOLVER.MAX_ITER == 2
    assert saved.MODEL.META_ARCHITECTURE == "RetinaNet"
    assert saved.MODEL.RETINANET.NUM_CLASSES == 1

    assert (out / "log.txt").is_file()
    assert (out / "last_checkpoint").read_text(encoding="utf-8").strip() == "model_final.pth"
    checkpoint = torch.load(str(out / "model_final.pth"), map_location="cpu")
    assert checkpoint["iteration"] == 1
    assert len(checkpoint["model"]) > 0

    metrics = read_metrics(out)
    assert [m["iteration"] for m in metrics] == [1]
    assert {"total_loss", "loss_cls", "loss_box_reg", "lr"} <= set(metrics[0])
    assert metrics[0]["lr"] == pytest.approx(0.0001)
    assert metrics[0]["total_loss"] == pytest.approx(
        metrics[0]["loss_cls"] + metrics[0]["loss_box_reg"], rel=1e-4
    )


def test_resume_continues_after_the_last_finished_iteration(tmp_path, tiny_dataset, config_file):
    out = tmp_path / "out"
    run_program(train_args(config_file, out, tiny_dataset, "DATASETS.TEST", "()"))
    first = torch.load(str(out / "model_final.pth"), map_location="cpu")
    assert first["iteration"] == 1

    run_program(
        ["--resume"]
        + train_args(config_file, out, tiny_dataset, "DATASETS.TEST", "()", "SOLVER.MAX_ITER", "4")
    )
    second = torch.load(str(out / "model_final.pth"), map_location="cpu")
    assert second["iteration"] == 3
    assert [m["iteration"] for m in read_metrics(out)] == [1, 3]
    saved = get_cfg()
    saved.merge_from_file(str(out / "config.yaml"))
    assert saved.SOLVER.MAX_ITER == 4


def test_eval_only_with_coco_dataset_writes_coco_results(tmp_path, capsys, tiny_dataset, config_file):
    MetadataCatalog.get(tiny_dataset).set(evaluator_type="coco")
    out = tmp_path / "out"
    run_program(
        ["--eval-only"]
        + train_args(config_file, out, tiny_dataset, "DATASETS.TEST", "('{}',)".format(tiny_dataset))
    )
    stdout = capsys.readouterr().out
    assert "eval_only=True" in stdout
    inference = out / "inference"
    converted = json.loads(
        (inference / (tiny_dataset + "_coco_format.json")).read_text(encoding="utf-8")
    )
    assert sorted(image["id"] for image in converted["images"]) == [0, 1]
    assert [c["name"] for c in converted["categories"]] == ["square"]
    assert len(converted["annotations"]) == 2
    results = json.loads((inference / "coco_instances_results.json").read_text(encoding="utf-8"))
    assert isinstance(results, list)
    assert (inference / "instances_predictions.pth").is_file()
    # evaluation only: nothing is trained, so no checkpoint is written
    assert not (out / "model_final.pth").exists()
    assert (out / "config.yaml").is_file()


def test_eval_only_with_unknown_evaluator_type_finishes_without_results(
    tmp_path, tiny_dataset, config_file
):
    MetadataCatalog.get(tiny_dataset).set(evaluator_type="no_such_type")
    out = tmp_path / "out"
    run_program(
        ["--eval-only"]
        + train_args(config_file, out, tiny_dataset, "DATASETS.TEST", "('{}',)".format(tiny_dataset))
    )
    assert (out / "config.yaml").is_file()
    assert not (out / "inference").exists()
    assert not (out / "model_final.pth").exists()


def test_help_names_the_program_and_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        run_program(["--help"])
    assert excinfo.value.code == 0
    stdout = capsys.readouterr().out
    assert "$ {} --num-gpus 8 --config-file cfg.yaml".format(PROGRAM) in stdout
    for option in ("--config-file", "--resume", "--eval-only", "--num-gpus", "--num-machines",
                   "--machine-rank", "--dist-url"):
        assert option in stdout
    assert "perform evaluation only" in stdout
    assert "Command Line Args" not in stdout


def test_non_integer_num_gpus_exits_with_status_two(capsys):
    with pytest.raises(SystemExit) as excinfo:
        run_program(["--num-gpus", "many"])
    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert "--num-gpus" in captured.err
    assert "Command Line Args" not in captured.out


def test_without_config_file_prints_arguments_then_fails(capsys):
    with pytest.raises(AssertionError, match="Config file '' does not exist!"):
        run_program([])
    stdout = capsys.readouterr().out
    assert stdout.startswith("Command Line Args: Namespace(config_file='', ")
    assert "num_gpus=1" in stdout
    assert "opts=[]" in stdout


def test_missing_config_file_is_named_in_the_error(tmp_path, capsys):
    missing = str(tmp_path / "absent.yaml")
    with pytest.raises(AssertionError) as excinfo:
        run_program(["--config-file", missing, "SOLVER.MAX_ITER", "3"])
    assert "Config file '{}' does not exist!".format(missing) in str(excinfo.value)
    stdout = capsys.readouterr().out
    assert "config_file='{}'".format(missing) in stdout
    assert "opts=['SOLVER.MAX_ITER', '3']" in stdout
    assert os.listdir(str(tmp_path)) == []
