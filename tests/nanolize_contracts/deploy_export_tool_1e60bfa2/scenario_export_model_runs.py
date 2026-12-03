"""Runs of tools/deploy/export_model.py: what each command line writes, reports or refuses."""
import contextlib
import io
import json
import logging
import os
import re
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


def script_path():
    for root in (Path(__file__).resolve().parents[3], Path.cwd()):
        candidate = root / "tools" / "deploy" / "export_model.py"
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError("tools/deploy/export_model.py")


class Messages(logging.Handler):
    """Keeps the messages the program itself logs (logger "detectron2")."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.messages = []

    def emit(self, record):
        if record.name == "detectron2":
            self.messages.append(record.getMessage())


class Run:
    """One run of the program; its log lines carry the time, so they are kept, not shown."""

    def __init__(self, arguments):
        script = script_path()
        handler = Messages()
        self.messages = handler.messages
        self.out = io.StringIO()
        self.err = io.StringIO()
        logger = logging.getLogger("detectron2")
        saved = sys.argv
        sys.argv = ["export_model.py"] + [str(a) for a in arguments]
        logger.addHandler(handler)
        # torch prints a once-only native warning straight to file descriptor 2
        keep = os.dup(2)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 2)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with contextlib.redirect_stdout(self.out), contextlib.redirect_stderr(self.err):
                    torch.manual_seed(0)
                    runpy.run_path(script, run_name="__main__")
        finally:
            os.dup2(keep, 2)
            os.close(keep)
            os.close(null)
            sys.argv = saved
            logger.removeHandler(handler)


def write_config(tmp_path):
    path = tmp_path / "tiny_retinanet.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def write_image(directory, name="sample.png", height=48, width=64, step=1):
    path = directory / name
    pixels = (np.arange(height * width * 3) * step % 251).astype("uint8")
    Image.fromarray(pixels.reshape(height, width, 3)).save(str(path))
    return path


def register_dataset(tmp_path):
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
    name = "export_tool_scenario_" + uuid.uuid4().hex
    register_coco_instances(name, {}, str(json_file), str(images))
    return name


def files_in(directory):
    return sorted(p.name for p in Path(directory).iterdir())


def kinds(messages):
    """The log lines without the paths and schemas they carry."""
    return [m.split(":")[0] for m in messages]


def usage_error(arguments):
    """The exit status of a command line the program refuses; its usage text is not shown."""
    try:
        Run(arguments)
    except SystemExit as error:
        return [error.code]
    return ["no exit"]


def scenario_tracing_torchscript_with_sample_image(tmp_path):
    output = tmp_path / "new" / "out"
    run = Run(
        [
            "--config-file",
            write_config(tmp_path),
            "--sample-image",
            write_image(tmp_path),
            "--output",
            output,
        ]
    )
    return {"files": files_in(output), "log": kinds(run.messages)}


def scenario_tracing_onnx_with_sample_image(tmp_path):
    output = tmp_path / "out"
    run = Run(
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
    return {"files": files_in(output), "log": kinds(run.messages)}


def scenario_scripting_torchscript_without_sample_input(tmp_path):
    output = tmp_path / "out"
    run = Run(
        [
            "--config-file",
            write_config(tmp_path),
            "--output",
            output,
            "--export-method",
            "scripting",
        ]
    )
    return {"files": files_in(output), "log": kinds(run.messages)}


def scenario_traced_model_output_layout(tmp_path):
    output = tmp_path / "out"
    Run(
        [
            "--config-file",
            write_config(tmp_path),
            "--sample-image",
            write_image(tmp_path, height=40, width=80),
            "--output",
            output,
        ]
    )
    model = torch.jit.load(str(output / "model.ts"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outputs = model(torch.zeros(3, 48, 96))
    return {
        "dims": [o.dim() for o in outputs],
        "dtypes": [str(o.dtype) for o in outputs],
        "last": outputs[-1].tolist(),
    }


def scenario_scripted_model_output_fields(tmp_path):
    output = tmp_path / "out"
    config = write_config(tmp_path)
    Run(["--config-file", config, "--output", output, "--export-method", "scripting"])
    model = torch.jit.load(str(output / "model.ts"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = model(({"image": torch.zeros(3, 64, 64)},))
    return [
        sorted((key, value.dim(), str(value.dtype)) for key, value in fields.items())
        for fields in results
    ]


def scenario_scripting_with_onnx_format(tmp_path):
    Run(
        [
            "--config-file",
            write_config(tmp_path),
            "--output",
            tmp_path / "out",
            "--export-method",
            "scripting",
            "--format",
            "onnx",
        ]
    )


def scenario_run_eval_after_tracing_to_onnx(tmp_path):
    Run(
        [
            "--config-file",
            write_config(tmp_path),
            "--sample-image",
            write_image(tmp_path),
            "--output",
            tmp_path / "out",
            "--format",
            "onnx",
            "--run-eval",
        ]
    )


def scenario_run_eval_after_scripting(tmp_path):
    Run(
        [
            "--config-file",
            write_config(tmp_path),
            "--output",
            tmp_path / "out",
            "--export-method",
            "scripting",
            "--run-eval",
        ]
    )


def scenario_run_eval_after_tracing_torchscript(tmp_path):
    output = tmp_path / "out"
    name = register_dataset(tmp_path)
    run = Run(
        [
            "--config-file",
            write_config(tmp_path),
            "--output",
            output,
            "--run-eval",
            "DATASETS.TEST",
            "('%s',)" % name,
            "TEST.DETECTIONS_PER_IMAGE",
            "4",
        ]
    )
    results = json.loads((output / "coco_instances_results.json").read_text(encoding="utf-8"))
    return {
        "files": files_in(output),
        "log": kinds(run.messages),
        "image_ids": sorted({r["image_id"] for r in results}),
        "keys": sorted({key for r in results for key in r}),
    }


def scenario_config_key_that_does_not_exist(tmp_path):
    Run(["--config-file", write_config(tmp_path), "--output", tmp_path / "out", "NO.SUCH_KEY", "1"])


def scenario_help_option():
    try:
        run_out = io.StringIO()
        with contextlib.redirect_stdout(run_out):
            saved = sys.argv
            sys.argv = ["export_model.py", "--help"]
            try:
                runpy.run_path(script_path(), run_name="__main__")
            finally:
                sys.argv = saved
    except SystemExit as error:
        return [error.code, sorted(set(re.findall(r"--[a-z][a-z-]*", run_out.getvalue())))]
    return "no exit"


def scenario_format_outside_the_choices(tmp_path):
    return usage_error(
        ["--config-file", write_config(tmp_path), "--output", tmp_path / "out", "--format", "pb"]
    ) + [(tmp_path / "out").exists()]


def scenario_export_method_outside_the_choices(tmp_path):
    return usage_error(
        [
            "--config-file",
            write_config(tmp_path),
            "--output",
            tmp_path / "out",
            "--export-method",
            "onnx",
        ]
    ) + [(tmp_path / "out").exists()]


def scenario_option_that_does_not_exist(tmp_path):
    return usage_error(
        ["--config-file", write_config(tmp_path), "--output", tmp_path / "out", "--weights", "x"]
    ) + [(tmp_path / "out").exists()]
