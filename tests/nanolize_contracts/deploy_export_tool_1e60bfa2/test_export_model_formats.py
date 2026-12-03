"""tools/deploy/export_model.py: what each export method and format writes."""
import json
import logging
import runpy
import sys
import uuid
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from detectron2.data.datasets import register_coco_instances
from detectron2.export import STABLE_ONNX_OPSET_VERSION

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


def write_image(tmp_path, name="sample.png", height=48, width=64):
    path = tmp_path / name
    pixels = (np.arange(height * width * 3) % 251).astype("uint8").reshape(height, width, 3)
    Image.fromarray(pixels).save(str(path))
    return path


def register_dataset(tmp_path):
    """A COCO-format dataset of one 40x80 image, registered under a fresh name."""
    images = tmp_path / "images"
    images.mkdir()
    write_image(images, "first.png", height=40, width=80)
    content = {
        "images": [{"id": 7, "file_name": "first.png", "height": 40, "width": 80}],
        "categories": [{"id": i, "name": "c%d" % i} for i in (1, 2, 3)],
        "annotations": [
            {
                "id": 1,
                "image_id": 7,
                "category_id": 2,
                "bbox": [8.0, 6.0, 30.0, 20.0],
                "area": 600.0,
                "iscrowd": 0,
            }
        ],
    }
    json_file = tmp_path / "annotations.json"
    json_file.write_text(json.dumps(content), encoding="utf-8")
    name = "export_tool_formats_" + uuid.uuid4().hex
    register_coco_instances(name, {}, str(json_file), str(images))
    return name


def files_in(directory):
    return sorted(p.name for p in Path(directory).iterdir())


def test_defaults_trace_a_torchscript_model(tmp_path):
    output = tmp_path / "deep" / "er" / "out"  # no part of it exists yet
    image = write_image(tmp_path)
    messages = run_tool(
        ["--config-file", write_config(tmp_path), "--sample-image", image, "--output", output]
    )

    assert files_in(output) == TORCHSCRIPT_FILES
    for name in TORCHSCRIPT_FILES:
        assert (output / name).stat().st_size > 0

    # neither --format nor --export-method was given
    assert messages[0].startswith("Command line arguments: ")
    assert "format='torchscript'" in messages[0]
    assert "export_method='tracing'" in messages[0]
    assert "run_eval=False" in messages[0]
    assert any(m.startswith("Inputs schema: ") for m in messages)
    assert any(m.startswith("Outputs schema: ") for m in messages)
    assert messages[-1] == "Success."

    # the traced model takes the image tensor alone and returns flat tensors:
    # boxes, classes, scores and the size of the image that was fed
    model = torch.jit.load(str(output / "model.ts"))
    # the 48x64 sample is resized so that its shorter side is INPUT.MIN_SIZE_TEST
    outputs = model(torch.zeros(3, 64, 85))
    assert len(outputs) == 4
    boxes, classes, scores, size = outputs
    count = boxes.shape[0]
    assert tuple(boxes.shape) == (count, 4)
    assert tuple(classes.shape) == (count,)
    assert tuple(scores.shape) == (count,)
    assert classes.dtype == torch.int64
    assert boxes.dtype == torch.float32
    assert scores.dtype == torch.float32
    assert size.tolist() == [64, 85]


def test_explicit_tracing_torchscript_equals_the_defaults(tmp_path):
    output = tmp_path / "out"
    messages = run_tool(
        [
            "--export-method",
            "tracing",
            "--format",
            "torchscript",
            "--config-file",
            write_config(tmp_path),
            "--sample-image",
            write_image(tmp_path),
            "--output",
            output,
        ]
    )
    assert files_in(output) == TORCHSCRIPT_FILES
    assert messages[-1] == "Success."


def test_tracing_to_onnx_writes_only_the_onnx_model(tmp_path):
    onnx = pytest.importorskip("onnx")
    output = tmp_path / "out"
    messages = run_tool(
        [
            "--config-file",
            write_config(tmp_path),
            "--sample-image",
            write_image(tmp_path),
            "--output",
            output,
            "--format",
            "onnx",
        ]
    )
    assert files_in(output) == ["model.onnx"]
    assert "format='onnx'" in messages[0]
    assert any(m.startswith("Inputs schema: ") for m in messages)
    assert any(m.startswith("Outputs schema: ") for m in messages)
    assert messages[-1] == "Success."

    model = onnx.load(str(output / "model.onnx"))
    onnx.checker.check_model(model)
    assert len(model.graph.input) == 1  # the image
    assert len(model.graph.output) == 4  # boxes, classes, scores, image size
    versions = [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]
    assert versions == [STABLE_ONNX_OPSET_VERSION]


def test_scripting_writes_a_model_that_returns_dicts(tmp_path):
    output = tmp_path / "out"
    # scripting needs no sample input: neither an image nor a dataset is given
    messages = run_tool(
        [
            "--config-file",
            write_config(tmp_path),
            "--output",
            output,
            "--export-method",
            "scripting",
        ]
    )
    assert files_in(output) == TORCHSCRIPT_FILES
    for name in TORCHSCRIPT_FILES:
        assert (output / name).stat().st_size > 0
    assert "export_method='scripting'" in messages[0]
    # the schemas are reported by tracing only
    assert not any(m.startswith("Inputs schema: ") for m in messages)
    assert not any(m.startswith("Outputs schema: ") for m in messages)
    assert messages[-1] == "Success."

    model = torch.jit.load(str(output / "model.ts"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = model(({"image": torch.zeros(3, 64, 96)},))
    assert isinstance(results, list)
    assert len(results) == 1  # one dict of fields for the one image
    for fields in results:
        assert sorted(fields) == ["pred_boxes", "pred_classes", "scores"]
        count = fields["scores"].shape[0]
        assert tuple(fields["pred_boxes"].shape) == (count, 4)
        assert tuple(fields["pred_classes"].shape) == (count,)
        assert fields["pred_classes"].dtype == torch.int64


def test_second_export_into_the_same_directory(tmp_path):
    output = tmp_path / "out"
    config = write_config(tmp_path)
    image = write_image(tmp_path)
    first = run_tool(["--config-file", config, "--sample-image", image, "--output", output])
    assert first[-1] == "Success."
    assert files_in(output) == TORCHSCRIPT_FILES

    # the directory exists now and holds a model: an ONNX export is added beside it
    second = run_tool(
        ["--config-file", config, "--sample-image", image, "--output", output, "--format", "onnx"]
    )
    assert second[-1] == "Success."
    assert files_in(output) == sorted(TORCHSCRIPT_FILES + ["model.onnx"])

    # and a scripted export replaces the traced model.ts
    third = run_tool(["--config-file", config, "--output", output, "--export-method", "scripting"])
    assert third[-1] == "Success."
    assert files_in(output) == sorted(TORCHSCRIPT_FILES + ["model.onnx"])
    model = torch.jit.load(str(output / "model.ts"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = model(({"image": torch.zeros(3, 64, 64)},))
    assert isinstance(results, list)
    assert sorted(results[0]) == ["pred_boxes", "pred_classes", "scores"]


def test_sample_input_comes_from_the_test_dataset_without_sample_image(tmp_path):
    output = tmp_path / "out"
    name = register_dataset(tmp_path)
    messages = run_tool(
        [
            "--config-file",
            write_config(tmp_path),
            "--output",
            output,
            "DATASETS.TEST",
            "('%s',)" % name,
        ]
    )
    assert "sample_image=None" in messages[0]
    assert messages[-1] == "Success."
    assert files_in(output) == TORCHSCRIPT_FILES
    model = torch.jit.load(str(output / "model.ts"))
    # the 40x80 image of the dataset is resized to 48x96 (INPUT.MAX_SIZE_TEST)
    outputs = model(torch.zeros(3, 48, 96))
    assert len(outputs) == 4
    assert outputs[-1].tolist() == [48, 96]


def test_tracing_without_sample_image_needs_a_registered_dataset(tmp_path):
    output = tmp_path / "out"
    name = "export_tool_never_registered_" + uuid.uuid4().hex
    with pytest.raises(KeyError, match=name):
        run_tool(
            [
                "--config-file",
                write_config(tmp_path),
                "--output",
                output,
                "DATASETS.TEST",
                "('%s',)" % name,
            ]
        )
    assert files_in(output) == []
