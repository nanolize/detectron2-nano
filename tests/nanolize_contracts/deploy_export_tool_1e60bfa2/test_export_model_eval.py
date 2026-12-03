"""tools/deploy/export_model.py --run-eval: evaluation of the exported model."""
import json
import logging
import runpy
import sys
import uuid
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from detectron2.data.datasets import register_coco_instances

CONFIG = """\
VERSION: 2
MODEL:
  META_ARCHITECTURE: "RetinaNet"
  WEIGHTS: ""
  DEVICE: "cpu"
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
    SIZES: [[32], [64], [128], [256], [512]]
  RETINANET:
    NUM_CLASSES: 3
    NUM_CONVS: 1
    SCORE_THRESH_TEST: 0.0
INPUT:
  MIN_SIZE_TEST: 64
  MAX_SIZE_TEST: 96
"""

TORCHSCRIPT_FILES = [
    "model.ts",
    "model.txt",
    "model_ts_IR.txt",
    "model_ts_IR_inlined.txt",
    "model_ts_code.txt",
]


def script_path():
    for root in (Path(__file__).resolve().parents[3], Path.cwd()):
        candidate = root / "tools" / "deploy" / "export_model.py"
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("tools/deploy/export_model.py")


class Messages(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def run_tool(arguments):
    """Run the program as ``python tools/deploy/export_model.py <arguments>``."""
    script = script_path()
    handler = Messages()
    logger = logging.getLogger("detectron2")
    saved = sys.argv
    sys.argv = [script] + [str(a) for a in arguments]
    logger.addHandler(handler)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.manual_seed(0)
            runpy.run_path(script, run_name="__main__")
    finally:
        sys.argv = saved
        logger.removeHandler(handler)
    return handler.messages


def write_config(tmp_path):
    path = tmp_path / "tiny_retinanet.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def write_image(directory, name, height=48, width=64, step=1):
    path = directory / name
    pixels = (np.arange(height * width * 3) * step % 251).astype("uint8")
    Image.fromarray(pixels.reshape(height, width, 3)).save(str(path))
    return path


def register_dataset(tmp_path):
    """A COCO-format dataset of two 48x64 images (ids 7 and 9) under a fresh name."""
    images = tmp_path / "images"
    images.mkdir()
    write_image(images, "first.png", step=1)
    write_image(images, "second.png", step=3)
    content = {
        "images": [
            {"id": 7, "file_name": "first.png", "height": 48, "width": 64},
            {"id": 9, "file_name": "second.png", "height": 48, "width": 64},
        ],
        "categories": [{"id": i, "name": "c%d" % i} for i in (11, 12, 13)],
        "annotations": [
            {
                "id": 1,
                "image_id": 7,
                "category_id": 12,
                "bbox": [8.0, 6.0, 30.0, 20.0],
                "area": 600.0,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 9,
                "category_id": 13,
                "bbox": [20.0, 10.0, 24.0, 30.0],
                "area": 720.0,
                "iscrowd": 0,
            },
        ],
    }
    json_file = tmp_path / "annotations.json"
    json_file.write_text(json.dumps(content), encoding="utf-8")
    name = "export_tool_eval_" + uuid.uuid4().hex
    register_coco_instances(name, {}, str(json_file), str(images))
    return name


def files_in(directory):
    return sorted(p.name for p in Path(directory).iterdir())


def read_results(output):
    return json.loads((output / "coco_instances_results.json").read_text(encoding="utf-8"))


def test_run_eval_evaluates_the_traced_model_on_the_test_dataset(tmp_path):
    output = tmp_path / "out"
    name = register_dataset(tmp_path)
    messages = run_tool(
        [
            "--config-file",
            write_config(tmp_path),
            "--output",
            output,
            "--run-eval",
            "DATASETS.TEST",
            "('%s',)" % name,
            "TEST.DETECTIONS_PER_IMAGE",
            "5",
        ]
    )
    assert "run_eval=True" in messages[0]
    assert messages[-1] == "Success."

    # the evaluator writes its files into the --output directory, beside the model
    names = files_in(output)
    for expected in TORCHSCRIPT_FILES + ["coco_instances_results.json"]:
        assert expected in names

    # detections of both images of the dataset, in the dataset's own image and
    # category ids, at the sizes the images have in the dataset
    results = read_results(output)
    assert {r["image_id"] for r in results} == {7, 9}
    assert {r["category_id"] for r in results} <= {11, 12, 13}
    for image_id in (7, 9):
        count = len([r for r in results if r["image_id"] == image_id])
        assert 1 <= count <= 5  # TEST.DETECTIONS_PER_IMAGE of the command line
    for r in results:
        x, y, w, h = r["bbox"]
        assert -1e-3 <= x and -1e-3 <= y
        assert x + w <= 64 + 1e-3
        assert y + h <= 48 + 1e-3
        assert 0.0 < r["score"] <= 1.0

    # the results are reported in the csv format, for boxes
    copypaste = [m for m in messages if m.startswith("copypaste: ")]
    assert copypaste[0] == "copypaste: Task: bbox"
    assert copypaste[1] == "copypaste: AP,AP50,AP75,APs,APm,APl"
    assert len(copypaste) == 3
    assert len(copypaste[2][len("copypaste: "):].split(",")) == 6


def test_without_run_eval_nothing_is_evaluated(tmp_path):
    output = tmp_path / "out"
    name = register_dataset(tmp_path)
    arguments = [
        "--config-file",
        write_config(tmp_path),
        "--output",
        output,
        "DATASETS.TEST",
        "('%s',)" % name,
    ]
    messages = run_tool(arguments)
    assert "run_eval=False" in messages[0]
    assert messages[-1] == "Success."
    assert files_in(output) == TORCHSCRIPT_FILES
    assert not any(m.startswith("copypaste: ") for m in messages)

    # the same command with --run-eval, into the same directory, adds the evaluation
    messages = run_tool(arguments[:4] + ["--run-eval"] + arguments[4:])
    assert messages[-1] == "Success."
    assert "coco_instances_results.json" in files_in(output)
    assert {r["image_id"] for r in read_results(output)} == {7, 9}
    assert "copypaste: Task: bbox" in messages
