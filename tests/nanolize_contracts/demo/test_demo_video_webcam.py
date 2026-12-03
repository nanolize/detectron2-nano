"""demo/demo.py on a video file and with --webcam: what it writes and what it refuses."""
import logging
import numpy as np
import os
import pathlib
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


BASE = ["--config-file", str(CONFIG), "--confidence-threshold", "2"]


def write_video(path: pathlib.Path) -> str:
    """Three frames of 64x48; skips where this OpenCV cannot write the file."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 48), True)
    frame = np.zeros((48, 64, 3), np.uint8)
    frame[:] = (10, 120, 250)
    for _ in range(3):
        writer.write(frame)
    writer.release()
    if not path.is_file() or len(frames_of(path)) != 3:
        pytest.skip("this OpenCV writes no mp4v video")
    return str(path)


def frames_of(path: pathlib.Path) -> List[tuple]:
    video = cv2.VideoCapture(str(path))
    shapes = []
    while True:
        success, frame = video.read()
        if not success:
            break
        shapes.append(frame.shape)
    video.release()
    return shapes


def test_webcam_takes_no_output(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "out.mp4"
    with pytest.raises(AssertionError) as refused:
        run_demo(BASE + ["--webcam", "--output", str(target)] + OPTS, tmp_path)
    assert str(refused.value) == "output not yet supported with --webcam!"
    assert not target.exists()


def test_video_input_that_is_no_file(tmp_path: pathlib.Path) -> None:
    with pytest.raises(AssertionError):
        run_demo(BASE + ["--video-input", str(tmp_path / "none.mp4")] + OPTS, tmp_path)


def test_video_is_written_into_output_directory(tmp_path: pathlib.Path) -> None:
    source = write_video(tmp_path / "clip.mp4")
    target = tmp_path / "out"
    target.mkdir()
    run_demo(BASE + ["--video-input", source, "--output", str(target)] + OPTS, tmp_path)
    (written,) = list(target.iterdir())
    # the name of the input, with the extension of the codec the program found
    assert written.stem == "clip"
    assert written.suffix in (".mkv", ".mp4")
    assert frames_of(written) == [(48, 64, 3)] * 3


def test_video_output_file_is_written_once_and_never_replaced(tmp_path: pathlib.Path) -> None:
    source = write_video(tmp_path / "clip.mp4")
    target = tmp_path / "result.mp4"
    arguments = BASE + ["--video-input", source, "--output", str(target)] + OPTS
    run_demo(arguments, tmp_path)
    assert frames_of(target) == [(48, 64, 3)] * 3
    size = target.stat().st_size
    with pytest.raises(AssertionError) as refused:
        run_demo(arguments, tmp_path)
    assert str(refused.value) == str(target)
    assert target.stat().st_size == size
