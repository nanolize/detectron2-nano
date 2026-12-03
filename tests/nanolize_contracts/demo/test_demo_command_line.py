"""The command line of demo/demo.py: its options, their defaults and what it refuses."""
import logging
import os
import pathlib
import runpy
import sys
from typing import List, Optional
import pytest
import torch
import torch.multiprocessing

from detectron2.utils.logger import setup_logger

REPO = pathlib.Path(__file__).resolve().parents[3]
DEMO_DIR = REPO / "demo"
PROGRAM = DEMO_DIR / "demo.py"
CONFIG = REPO / "configs" / "quick_schedules" / "mask_rcnn_R_50_FPN_inference_acc_test.yaml"
# No download, the processor named, and a tiny network input: the program then runs in a second.
OPTS = ["--opts", "MODEL.WEIGHTS", "", "MODEL.DEVICE", "cpu"]
OPTS += ["INPUT.MIN_SIZE_TEST", "64", "INPUT.MAX_SIZE_TEST", "96"]


def collector(messages: List[str]) -> logging.Handler:
    class Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    return Collector()


def run_demo(
    arguments: List[str], scratch: pathlib.Path, logged: Optional[List[str]] = None
) -> List[str]:
    """
    Run the program as ``python demo/demo.py <arguments>`` does and return what it logged.

    The program asks for its predictor classes under ``vision.fair.detectron2.demo.predictor``,
    a path that no checkout has. The directory of the script, which the interpreter puts first
    on the module path for a user, holds them: a package of that name in ``scratch`` hands the
    program the project's own classes, and nothing of the test's.
    """
    package = scratch / "module_path" / "vision" / "fair" / "detectron2" / "demo"
    package.mkdir(parents=True, exist_ok=True)
    for directory in (package, package.parent, package.parent.parent, package.parents[2]):
        (directory / "__init__.py").write_text("", encoding="utf-8")
    (package / "predictor.py").write_text("from predictor import *  # noqa\n", encoding="utf-8")

    messages: List[str] = [] if logged is None else logged
    handler = collector(messages)
    logger = setup_logger()
    saved_argv, saved_path = sys.argv, list(sys.path)
    saved_columns = os.environ.get("COLUMNS")
    start_method = torch.multiprocessing.get_start_method(allow_none=True)
    torch.manual_seed(0)
    logger.addHandler(handler)
    sys.path[:0] = [str(DEMO_DIR), str(scratch / "module_path")]
    sys.argv = [str(PROGRAM)] + list(arguments)
    os.environ["COLUMNS"] = "200"
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = saved_argv
        sys.path[:] = saved_path
        if saved_columns is None:
            os.environ.pop("COLUMNS", None)
        else:
            os.environ["COLUMNS"] = saved_columns
        logger.removeHandler(handler)
        torch.multiprocessing.set_start_method(start_method, force=True)
        for name in sorted(sys.modules):
            if name == "predictor" or name == "vision" or name.startswith("vision."):
                sys.modules.pop(name)
    return messages


OPTIONS = [
    "--config-file FILE",
    "--webcam",
    "--video-input VIDEO_INPUT",
    "--input INPUT [INPUT ...]",
    "--output OUTPUT",
    "--confidence-threshold CONFIDENCE_THRESHOLD",
    "--opts ...",
]


def test_help_names_every_option(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as stopped:
        run_demo(["--help"], tmp_path)
    assert stopped.value.code == 0
    captured = capsys.readouterr()
    text = " ".join(captured.out.split())
    assert text.startswith("usage: demo.py [-h]")
    assert "Detectron2 demo for builtin configs" in text
    for option in OPTIONS:
        assert option in text
    assert "--config-file FILE path to config file" in text
    assert "--webcam Take inputs from webcam." in text
    assert "--video-input VIDEO_INPUT Path to video file." in text
    assert "Minimum score for instance predictions to be shown" in text
    assert captured.err == ""


@pytest.mark.parametrize(
    "arguments, complaint",
    [
        (
            ["--confidence-threshold", "high"],
            "argument --confidence-threshold: invalid float value: 'high'",
        ),
        (["--no-such-option"], "unrecognized arguments: --no-such-option"),
        (["--input"], "argument --input: expected at least one argument"),
        (["--video-input"], "argument --video-input: expected one argument"),
        (["--output"], "argument --output: expected one argument"),
        (["--webcam", "yes"], "unrecognized arguments: yes"),
    ],
)
def test_bad_command_line_exits_with_2(
    arguments: List[str], complaint: str, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run_demo(arguments, tmp_path)
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.rstrip().endswith("demo.py: error: " + complaint)
    assert captured.out == ""


def test_defaults_are_logged_and_nothing_is_written(tmp_path: pathlib.Path) -> None:
    messages = run_demo(["--config-file", str(CONFIG)] + OPTS, tmp_path)
    expected = (
        "Arguments: Namespace(config_file={!r}, webcam=False, video_input=None, input=None, "
        "output=None, confidence_threshold=0.5, opts={!r})".format(str(CONFIG), OPTS[1:])
    )
    assert messages[0] == expected
    assert sorted(path.name for path in tmp_path.iterdir()) == ["module_path"]


def test_options_given_are_logged(tmp_path: pathlib.Path) -> None:
    arguments = ["--config-file", str(CONFIG), "--video-input", str(tmp_path / "no.mp4")]
    arguments += ["--confidence-threshold", "0.25", "--webcam", "--output", "somewhere"]
    arguments += ["--input", str(tmp_path / "no*.png")]
    messages: List[str] = []
    with pytest.raises(AssertionError):
        run_demo(arguments + OPTS, tmp_path, messages)
    expected = (
        "Arguments: Namespace(config_file={!r}, webcam=True, video_input={!r}, input={!r}, "
        "output='somewhere', confidence_threshold=0.25, opts={!r})"
    ).format(str(CONFIG), str(tmp_path / "no.mp4"), [str(tmp_path / "no*.png")], OPTS[1:])
    assert messages[0] == expected


def test_config_file_that_does_not_exist(tmp_path: pathlib.Path) -> None:
    missing = tmp_path / "missing.yaml"
    with pytest.raises(AssertionError) as refused:
        run_demo(["--config-file", str(missing)] + OPTS, tmp_path)
    assert str(missing) in str(refused.value)


def test_opts_reach_the_model_that_is_built(tmp_path: pathlib.Path) -> None:
    arguments = ["--config-file", str(CONFIG)] + OPTS
    with pytest.raises(KeyError) as refused:
        run_demo(arguments + ["MODEL.META_ARCHITECTURE", "NoSuchArch"], tmp_path)
    assert "NoSuchArch" in str(refused.value)
    # the same command line without the override builds its model and ends
    assert run_demo(arguments, tmp_path)[0].startswith("Arguments: Namespace(")


def test_opts_take_everything_after_them(tmp_path: pathlib.Path) -> None:
    # what follows --opts is a list of KEY VALUE pairs, also where it looks like an option
    arguments = ["--config-file", str(CONFIG)] + OPTS + ["--webcam", "--output"]
    with pytest.raises(AssertionError) as refused:
        run_demo(arguments, tmp_path)
    assert "--webcam" in str(refused.value)


def test_opts_key_that_no_config_has(tmp_path: pathlib.Path) -> None:
    arguments = ["--config-file", str(CONFIG)] + OPTS + ["NO.SUCH.KEY", "1"]
    with pytest.raises(AssertionError) as refused:
        run_demo(arguments, tmp_path)
    assert "NO.SUCH.KEY" in str(refused.value)


def test_opts_without_a_value_for_a_key(tmp_path: pathlib.Path) -> None:
    arguments = ["--config-file", str(CONFIG)] + OPTS + ["MODEL.META_ARCHITECTURE"]
    with pytest.raises(AssertionError):
        run_demo(arguments, tmp_path)
