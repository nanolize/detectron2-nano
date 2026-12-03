"""What demo/demo.py prints, logs and refuses for one command line each."""
import contextlib
import io
import logging
import os
import pathlib
import re
import runpy
import sys
from typing import Dict, List, Optional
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


BASE = ["--config-file", str(CONFIG)]


def show(arguments: List[str], scratch: pathlib.Path) -> Dict[str, object]:
    """The exit status or the refusal of one run, its output and its own log lines."""
    out, err = io.StringIO(), io.StringIO()
    messages: List[str] = []
    shown: Dict[str, object] = {}
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            run_demo(arguments, scratch, messages)
        except SystemExit as stopped:
            shown["exit"] = stopped.code
            shown["stdout"] = out.getvalue()
            shown["stderr"] = err.getvalue()
        except (AssertionError, KeyError) as refused:
            shown["error"] = type(refused).__name__
            shown["message"] = str(refused)
    logged = [m for m in messages if m.startswith("Arguments: ") or re.search(r" in [\d.]+s$", m)]
    logged = [re.sub(r" in [\d.]+s$", " in <seconds>s", m) for m in logged]
    logged = [m.replace(str(scratch), "<tmp>").replace(str(REPO), "<repo>") for m in logged]
    shown["logged"] = logged
    return {key: text(value, scratch) for key, value in shown.items()}


def text(value: object, scratch: pathlib.Path) -> object:
    if isinstance(value, str):
        return value.replace(str(scratch), "<tmp>").replace(str(REPO), "<repo>")
    return value


def scenario_help_option(tmp_path: pathlib.Path) -> Dict[str, object]:
    return show(["--help"], tmp_path)


def scenario_confidence_threshold_not_a_number(tmp_path: pathlib.Path) -> Dict[str, object]:
    return show(["--confidence-threshold", "high"], tmp_path)


def scenario_unknown_option(tmp_path: pathlib.Path) -> Dict[str, object]:
    return show(["--no-such-option"], tmp_path)


def scenario_input_without_a_path(tmp_path: pathlib.Path) -> Dict[str, object]:
    return show(["--input"], tmp_path)


def scenario_no_input_given(tmp_path: pathlib.Path) -> Dict[str, object]:
    return show(BASE + OPTS, tmp_path)


def scenario_webcam_with_output(tmp_path: pathlib.Path) -> Dict[str, object]:
    return show(BASE + ["--webcam", "--output", str(tmp_path / "out.mp4")] + OPTS, tmp_path)


def scenario_input_pattern_without_match(tmp_path: pathlib.Path) -> Dict[str, object]:
    return show(BASE + ["--input", str(tmp_path / "none*.png")] + OPTS, tmp_path)


def scenario_opts_unknown_meta_architecture(tmp_path: pathlib.Path) -> Dict[str, object]:
    return show(BASE + OPTS + ["MODEL.META_ARCHITECTURE", "NoSuchArch"], tmp_path)


def scenario_opts_unknown_key(tmp_path: pathlib.Path) -> Dict[str, object]:
    return show(BASE + OPTS + ["NO.SUCH.KEY", "1"], tmp_path)
