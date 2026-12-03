"""demo/demo.py on images: what it reports of each input and where it saves the visualization."""
import logging
import numpy as np
import os
import pathlib
import re
import runpy
import sys
from typing import List, Optional
import cv2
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


BASE = ["--config-file", str(CONFIG)]
COLOR = (10, 120, 250)  # blue, green, red


def write_image(path: pathlib.Path) -> str:
    image = np.zeros((48, 64, 3), np.uint8)
    image[:] = COLOR
    assert cv2.imwrite(str(path), image)
    return str(path)


def reports(messages: List[str], path: str) -> List[str]:
    return [message for message in messages if message.startswith(path + ": ")]


def test_image_without_detections_is_saved_unchanged(tmp_path: pathlib.Path) -> None:
    source = write_image(tmp_path / "in.png")
    target = tmp_path / "out.png"
    # no score is above 1: nothing is detected, and nothing is drawn
    arguments = BASE + ["--input", source, "--output", str(target), "--confidence-threshold", "2"]
    messages = run_demo(arguments + OPTS, tmp_path)
    (report,) = reports(messages, source)
    assert re.fullmatch(re.escape(source) + r": detected 0 instances in \d+\.\d\ds", report)
    saved = cv2.imread(str(target))
    assert saved.shape == (48, 64, 3)
    assert np.abs(saved.astype(int) - np.array(COLOR)).max() <= 1


def test_threshold_below_every_score_keeps_detections(tmp_path: pathlib.Path) -> None:
    source = write_image(tmp_path / "in.png")
    target = tmp_path / "out.png"
    arguments = BASE + ["--input", source, "--output", str(target), "--confidence-threshold=-1"]
    messages = run_demo(arguments + OPTS, tmp_path)
    (report,) = reports(messages, source)
    found = re.fullmatch(re.escape(source) + r": detected (\d+) instances in \d+\.\d\ds", report)
    assert found is not None
    assert int(found.group(1)) >= 1
    assert cv2.imread(str(target)).shape == (48, 64, 3)


def test_glob_pattern_fills_output_directory(tmp_path: pathlib.Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    first, second = write_image(images / "a.png"), write_image(images / "b.png")
    (images / "notes.txt").write_text("no image", encoding="utf-8")
    target = tmp_path / "out"
    target.mkdir()
    arguments = BASE + ["--input", str(images / "*.png"), "--output", str(target)]
    messages = run_demo(arguments + ["--confidence-threshold", "2"] + OPTS, tmp_path)
    assert sorted(path.name for path in target.iterdir()) == ["a.png", "b.png"]
    assert len(reports(messages, first)) == 1
    assert len(reports(messages, second)) == 1
    assert cv2.imread(str(target / "b.png")).shape == (48, 64, 3)


def test_listed_images_fill_output_directory_in_order(tmp_path: pathlib.Path) -> None:
    first, second = write_image(tmp_path / "b.png"), write_image(tmp_path / "a.png")
    target = tmp_path / "out"
    target.mkdir()
    arguments = BASE + ["--input", first, second, "--output", str(target)]
    messages = run_demo(arguments + ["--confidence-threshold", "2"] + OPTS, tmp_path)
    assert sorted(path.name for path in target.iterdir()) == ["a.png", "b.png"]
    order = [message.split(": ")[0] for message in messages if ": detected " in message]
    assert order == [first, second]


def test_listed_images_need_a_directory_as_output(tmp_path: pathlib.Path) -> None:
    first, second = write_image(tmp_path / "a.png"), write_image(tmp_path / "b.png")
    target = tmp_path / "out.png"
    arguments = BASE + ["--input", first, second, "--output", str(target)]
    with pytest.raises(AssertionError) as refused:
        run_demo(arguments + ["--confidence-threshold", "2"] + OPTS, tmp_path)
    assert str(refused.value) == "Please specify a directory with args.output"
    assert not target.exists()


def test_pattern_that_matches_no_file(tmp_path: pathlib.Path) -> None:
    arguments = BASE + ["--input", str(tmp_path / "none*.png"), "--output", str(tmp_path / "o")]
    with pytest.raises(AssertionError) as refused:
        run_demo(arguments + OPTS, tmp_path)
    assert str(refused.value) == "The input path(s) was not found"
    assert not (tmp_path / "o").exists()


def test_config_without_instances_reports_finished(tmp_path: pathlib.Path) -> None:
    source = write_image(tmp_path / "in.png")
    target = tmp_path / "out.png"
    config = REPO / "configs" / "Misc" / "semantic_R_50_FPN_1x.yaml"
    arguments = ["--config-file", str(config), "--input", source, "--output", str(target)]
    messages = run_demo(arguments + OPTS, tmp_path)
    (report,) = reports(messages, source)
    assert re.fullmatch(re.escape(source) + r": finished in \d+\.\d\ds", report)
    assert cv2.imread(str(target)).shape == (48, 64, 3)
