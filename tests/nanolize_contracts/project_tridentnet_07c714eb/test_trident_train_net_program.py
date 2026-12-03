"""projects/TridentNet/train_net.py, run as a program on a one-image dataset (CPU, no network)."""
import json
import logging
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode


def project_dir():
    for base in list(Path(__file__).resolve().parents) + [Path.cwd()]:
        candidate = base / "projects" / "TridentNet"
        if (candidate / "train_net.py").is_file():
            return candidate
    raise RuntimeError("projects/TridentNet not found")


CONFIG = "tridentnet_fast_R_50_C4_1x.yaml"

# A narrow network on the processor, so that a run takes seconds.
SMALL = [
    "MODEL.DEVICE", "cpu",
    "MODEL.WEIGHTS", "",
    "MODEL.RESNETS.STEM_OUT_CHANNELS", "8",
    "MODEL.RESNETS.WIDTH_PER_GROUP", "4",
    "MODEL.RESNETS.RES2_OUT_CHANNELS", "16",
    "MODEL.ROI_HEADS.NUM_CLASSES", "1",
    "MODEL.RPN.PRE_NMS_TOPK_TEST", "50",
    "MODEL.RPN.POST_NMS_TOPK_TEST", "20",
    "MODEL.RPN.PRE_NMS_TOPK_TRAIN", "50",
    "MODEL.RPN.POST_NMS_TOPK_TRAIN", "20",
    "MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE", "8",
    "MODEL.ROI_HEADS.SCORE_THRESH_TEST", "0.0",
    "TEST.DETECTIONS_PER_IMAGE", "5",
    "INPUT.MIN_SIZE_TEST", "64",
    "INPUT.MAX_SIZE_TEST", "64",
    "INPUT.MIN_SIZE_TRAIN", "(64,)",
    "INPUT.MAX_SIZE_TRAIN", "64",
    "DATALOADER.NUM_WORKERS", "0",
    "SEED", "7",
]  # fmt: skip


@pytest.fixture
def dataset(tmp_path):
    """A registered dataset of one 64x64 image with one box, and its name."""
    name = "trident_tiny_" + tmp_path.name.replace("-", "_")
    pixels = np.random.RandomState(0).randint(0, 255, size=(64, 64, 3)).astype(np.uint8)
    image_file = tmp_path / "image.png"
    Image.fromarray(pixels).save(str(image_file))

    def load():
        return [
            {
                "file_name": str(image_file),
                "height": 64,
                "width": 64,
                "image_id": 1,
                "annotations": [
                    {
                        "bbox": [8.0, 8.0, 40.0, 48.0],
                        "bbox_mode": BoxMode.XYXY_ABS,
                        "category_id": 0,
                        "iscrowd": 0,
                    }
                ],
            }
        ]

    DatasetCatalog.register(name, load)
    MetadataCatalog.get(name).set(thing_classes=["thing"])
    yield name
    DatasetCatalog.remove(name)
    MetadataCatalog.remove(name)


def run_program(argv):
    """Run train_net.py as ``python train_net.py <argv>`` from the project directory does."""
    project = project_dir()
    script = str(project / "train_net.py")
    saved_argv = list(sys.argv)
    saved_path = list(sys.path)
    loggers = [logging.getLogger(n) for n in ("detectron2", "fvcore", "")]
    saved_handlers = [list(logger.handlers) for logger in loggers]
    threads = torch.get_num_threads()
    sys.path.insert(0, str(project))
    sys.argv = [script] + list(argv)
    code = None
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        code = exc.code
    finally:
        sys.argv = saved_argv
        sys.path[:] = saved_path
        torch.set_num_threads(threads)
        for logger, handlers in zip(loggers, saved_handlers):
            for handler in list(logger.handlers):
                if handler not in handlers:
                    logger.removeHandler(handler)
                    handler.close()
    return code


def test_help_prints_usage_and_exits_with_zero(capsys):
    code = run_program(["--help"])
    assert code == 0
    out = capsys.readouterr().out
    assert "usage:" in out
    for option in ("--config-file", "--eval-only", "--resume", "--num-gpus"):
        assert option in out
    assert "Command Line Args:" not in out


def test_unknown_option_exits_with_two(capsys):
    code = run_program(["--no-such-option"])
    assert code == 2
    captured = capsys.readouterr()
    assert "--no-such-option" in captured.err
    assert "Command Line Args:" not in captured.out


def check_results(results):
    """Detections of the one image, in COCO result format, within TEST.DETECTIONS_PER_IMAGE."""
    assert 1 <= len(results) <= 5
    for r in results:
        assert sorted(r) == ["bbox", "category_id", "image_id", "score"]
        assert r["image_id"] == 1
        assert r["category_id"] == 0
        assert 0.0 <= r["score"] <= 1.0
        x, y, w, h = r["bbox"]
        assert x >= 0 and y >= 0 and w >= 0 and h >= 0
        assert x + w <= 64.01 and y + h <= 64.01


def eval_argv(config, out_dir, dataset, extra=()):
    return (
        ["--config-file", str(config), "--eval-only"]
        + SMALL
        + ["DATASETS.TEST", "('%s',)" % dataset, "OUTPUT_DIR", str(out_dir)]
        + list(extra)
    )


def test_eval_only_writes_config_and_coco_results_under_inference(tmp_path, dataset, capsys):
    out_dir = tmp_path / "out"
    config = project_dir() / "configs" / CONFIG
    code = run_program(eval_argv(config, out_dir, dataset))
    assert code is None
    out = capsys.readouterr().out
    assert "Command Line Args: Namespace(" in out
    assert "eval_only=True" in out

    # the saved configuration holds the keys the program adds for TridentNet
    with open(str(out_dir / "config.yaml"), encoding="utf-8") as f:
        saved = yaml.safe_load(f)
    assert saved["MODEL"]["TRIDENT"] == {
        "BRANCH_DILATIONS": [1, 2, 3],
        "NUM_BRANCH": 3,
        "TEST_BRANCH_IDX": 1,
        "TRIDENT_STAGE": "res4",
    }
    assert saved["MODEL"]["BACKBONE"]["NAME"] == "build_trident_resnet_backbone"
    assert saved["MODEL"]["PROPOSAL_GENERATOR"]["NAME"] == "TridentRPN"
    assert saved["MODEL"]["ROI_HEADS"]["NAME"] == "TridentRes5ROIHeads"
    assert saved["MODEL"]["RESNETS"]["DEPTH"] == 50
    assert saved["OUTPUT_DIR"] == str(out_dir)
    assert saved["DATASETS"]["TEST"] == [dataset]

    # the evaluator is a COCO evaluator that writes into OUTPUT_DIR/inference
    inference = out_dir / "inference"
    with open(str(inference / (dataset + "_coco_format.json")), encoding="utf-8") as f:
        coco = json.load(f)
    assert [image["id"] for image in coco["images"]] == [1]
    assert [c["name"] for c in coco["categories"]] == ["thing"]
    assert [a["bbox"] for a in coco["annotations"]] == [[8.0, 8.0, 32.0, 40.0]]

    with open(str(inference / "coco_instances_results.json"), encoding="utf-8") as f:
        results = json.load(f)
    check_results(results)
    assert (inference / "instances_predictions.pth").is_file()
    # nothing is trained or checkpointed by --eval-only
    assert not (out_dir / "model_final.pth").exists()
    assert not (out_dir / "metrics.json").exists()


def test_eval_only_merging_all_branches_keeps_the_detection_limit(tmp_path, dataset, capsys):
    out_dir = tmp_path / "out"
    config = project_dir() / "configs" / CONFIG
    code = run_program(eval_argv(config, out_dir, dataset, ["MODEL.TRIDENT.TEST_BRANCH_IDX", "-1"]))
    assert code is None
    assert "Command Line Args: Namespace(" in capsys.readouterr().out
    with open(str(out_dir / "config.yaml"), encoding="utf-8") as f:
        saved = yaml.safe_load(f)
    assert saved["MODEL"]["TRIDENT"]["TEST_BRANCH_IDX"] == -1
    with open(str(out_dir / "inference" / "coco_instances_results.json"), encoding="utf-8") as f:
        results = json.load(f)
    # three branches give up to 5 detections each; the merged result is cut to 5 again
    check_results(results)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_eval_only_takes_trident_keys_from_a_config_file_of_its_own(tmp_path, dataset, capsys):
    config = tmp_path / "two_branches.yaml"
    config.write_text(
        "\n".join(
            [
                "MODEL:",
                '  META_ARCHITECTURE: "GeneralizedRCNN"',
                "  BACKBONE:",
                '    NAME: "build_trident_resnet_backbone"',
                "  ROI_HEADS:",
                '    NAME: "TridentRes5ROIHeads"',
                "  PROPOSAL_GENERATOR:",
                '    NAME: "TridentRPN"',
                "  TRIDENT:",
                "    NUM_BRANCH: 2",
                "    BRANCH_DILATIONS: [1, 2]",
                "    TEST_BRANCH_IDX: -1",
                "VERSION: 2",
                "",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    code = run_program(eval_argv(config, out_dir, dataset))
    assert code is None
    assert "Command Line Args: Namespace(" in capsys.readouterr().out
    with open(str(out_dir / "config.yaml"), encoding="utf-8") as f:
        saved = yaml.safe_load(f)
    assert saved["MODEL"]["TRIDENT"] == {
        "BRANCH_DILATIONS": [1, 2],
        "NUM_BRANCH": 2,
        "TEST_BRANCH_IDX": -1,
        "TRIDENT_STAGE": "res4",
    }
    with open(str(out_dir / "inference" / "coco_instances_results.json"), encoding="utf-8") as f:
        results = json.load(f)
    check_results(results)


def test_training_one_iteration_writes_losses_checkpoint_and_evaluates(tmp_path, dataset, capsys):
    out_dir = tmp_path / "out"
    config = project_dir() / "configs" / CONFIG
    argv = (
        ["--config-file", str(config)]
        + SMALL
        + [
            "DATASETS.TRAIN", "('%s',)" % dataset,
            "DATASETS.TEST", "('%s',)" % dataset,
            "OUTPUT_DIR", str(out_dir),
            "SOLVER.IMS_PER_BATCH", "1",
            "SOLVER.MAX_ITER", "1",
            "SOLVER.BASE_LR", "0.0001",
            "MODEL.BACKBONE.FREEZE_AT", "0",
        ]
    )  # fmt: skip
    code = run_program(argv)
    assert code is None
    out = capsys.readouterr().out
    assert "Command Line Args: Namespace(" in out
    assert "eval_only=False" in out

    assert (out_dir / "config.yaml").is_file()
    assert (out_dir / "model_final.pth").is_file()
    with open(str(out_dir / "last_checkpoint"), encoding="utf-8") as f:
        assert f.read().strip() == "model_final.pth"

    # the checkpoint holds the trident backbone under the usual ResNet names
    checkpoint = torch.load(str(out_dir / "model_final.pth"), map_location="cpu")
    assert checkpoint["iteration"] == 0
    model = checkpoint["model"]
    assert tuple(model["backbone.res4.0.conv2.weight"].shape) == (16, 16, 3, 3)
    assert tuple(model["backbone.res4.5.conv3.weight"].shape) == (64, 16, 1, 1)
    assert tuple(model["roi_heads.box_predictor.cls_score.weight"].shape) == (2, 128)

    with open(str(out_dir / "metrics.json"), encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    assert len(lines) >= 1
    merged = {}
    for line in lines:
        merged.update(line)
    for key in ("loss_cls", "loss_box_reg", "loss_rpn_cls", "loss_rpn_loc", "total_loss", "lr"):
        assert key in merged
        assert np.isfinite(merged[key])
    assert merged["total_loss"] > 0

    # after training, the test set is evaluated with the COCO evaluator of the program
    inference = out_dir / "inference"
    assert (inference / (dataset + "_coco_format.json")).is_file()
    with open(str(inference / "coco_instances_results.json"), encoding="utf-8") as f:
        results = json.load(f)
    check_results(results)
