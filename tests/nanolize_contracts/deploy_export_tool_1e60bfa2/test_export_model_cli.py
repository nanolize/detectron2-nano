"""Command line of tools/deploy/export_model.py: options, choices and refusals."""
import logging
import runpy
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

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


def run_tool(arguments, messages=None):
    """Run the program as ``python tools/deploy/export_model.py <arguments>``."""
    script = script_path()
    handler = Messages()
    if messages is not None:
        handler.messages = messages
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


def write_image(tmp_path):
    path = tmp_path / "sample.png"
    pixels = (np.arange(48 * 64 * 3) % 251).astype("uint8").reshape(48, 64, 3)
    Image.fromarray(pixels).save(str(path))
    return path


def files_in(directory):
    return sorted(p.name for p in Path(directory).iterdir())


def test_help_names_every_option_and_choice(capsys):
    with pytest.raises(SystemExit) as info:
        run_tool(["--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    for option in (
        "--config-file",
        "--export-method",
        "--format",
        "--output",
        "--run-eval",
        "--sample-image",
    ):
        assert option in out
    for choice in ("caffe2", "onnx", "torchscript", "caffe2_tracing", "tracing", "scripting"):
        assert choice in out


@pytest.mark.parametrize("option", ["--format", "--export-method"])
def test_value_outside_the_choices_is_a_usage_error(tmp_path, capsys, option):
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as info:
        run_tool(["--config-file", write_config(tmp_path), "--output", output, option, "bogus"])
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert option in err
    assert "bogus" in err
    # the command line is refused before anything is exported
    assert not output.exists()


def test_format_of_other_method_is_not_a_format(tmp_path, capsys):
    # "tracing" is an export method, not a format; "onnx" is a format, not a method
    output = tmp_path / "out"
    config = write_config(tmp_path)
    with pytest.raises(SystemExit) as info:
        run_tool(["--config-file", config, "--output", output, "--format", "tracing"])
    assert info.value.code == 2
    assert "--format" in capsys.readouterr().err
    with pytest.raises(SystemExit) as info:
        run_tool(["--config-file", config, "--output", output, "--export-method", "onnx"])
    assert info.value.code == 2
    assert "--export-method" in capsys.readouterr().err
    assert not output.exists()


def test_unknown_option_is_a_usage_error(tmp_path, capsys):
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as info:
        run_tool(["--config-file", write_config(tmp_path), "--output", output, "--no-such-option"])
    assert info.value.code == 2
    assert "--no-such-option" in capsys.readouterr().err
    assert not output.exists()


def test_config_file_that_does_not_exist_is_refused(tmp_path):
    missing = tmp_path / "no_such_config.yaml"
    with pytest.raises(AssertionError, match="no_such_config.yaml"):
        run_tool(["--config-file", missing, "--output", tmp_path / "out"])
    assert files_in(tmp_path) in ([], ["out"])
    assert not (tmp_path / "out" / "model.ts").exists()


def test_trailing_options_are_merged_into_the_config(tmp_path):
    # a key the configuration does not have is refused, which shows the pairs are read as config
    output = tmp_path / "out"
    with pytest.raises(AssertionError, match="NO.SUCH_KEY"):
        run_tool(
            ["--config-file", write_config(tmp_path), "--output", output, "NO.SUCH_KEY", "1"]
        )
    assert not (output / "model.ts").exists()


def test_scripting_only_supports_torchscript(tmp_path):
    output = tmp_path / "out"
    messages = []
    with pytest.raises(AssertionError) as info:
        run_tool(
            [
                "--config-file",
                write_config(tmp_path),
                "--output",
                output,
                "--export-method",
                "scripting",
                "--format",
                "onnx",
            ],
            messages,
        )
    assert str(info.value) == "Scripting only supports torchscript format."
    assert output.is_dir()
    assert files_in(output) == []
    assert "Success." not in messages


def test_run_eval_is_refused_after_an_onnx_export(tmp_path):
    output = tmp_path / "out"
    messages = []
    with pytest.raises(AssertionError) as info:
        run_tool(
            [
                "--config-file",
                write_config(tmp_path),
                "--sample-image",
                write_image(tmp_path),
                "--output",
                output,
                "--format",
                "onnx",
                "--run-eval",
            ],
            messages,
        )
    assert str(info.value) == (
        "Python inference is not yet implemented for export_method=tracing, format=onnx."
    )
    # the model was exported before the evaluation was refused
    assert files_in(output) == ["model.onnx"]
    assert (output / "model.onnx").stat().st_size > 0
    assert "Success." not in messages


def test_run_eval_is_refused_after_scripting(tmp_path):
    output = tmp_path / "out"
    messages = []
    with pytest.raises(AssertionError) as info:
        run_tool(
            [
                "--config-file",
                write_config(tmp_path),
                "--output",
                output,
                "--export-method",
                "scripting",
                "--run-eval",
            ],
            messages,
        )
    assert str(info.value) == (
        "Python inference is not yet implemented for export_method=scripting, format=torchscript."
    )
    assert "model.ts" in files_in(output)
    assert "Success." not in messages
