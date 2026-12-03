"""Inputs for the program datasets/prepare_ade20k_sem_seg.py, run in a fresh working directory.

The program draws a progress bar with rates and times on standard error; the functions keep
that out of what they show.
"""
import contextlib
import io
import os
import runpy
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROGRAM = Path(__file__).resolve().parents[3] / "datasets" / "prepare_ade20k_sem_seg.py"
VARIABLE = "DETECTRON2_DATASETS"


def base_of(tmp_path):
    return tmp_path / "datasets" / "ADEChallengeData2016"


def make_layout(tmp_path):
    base = base_of(tmp_path)
    for split in ("training", "validation"):
        (base / "annotations" / split).mkdir(parents=True)
    return base


def run_in(tmp_path, runs=1):
    """Run the program in tmp_path; give the name of the error it ended with, or None."""
    saved_argv = sys.argv
    saved_cwd = os.getcwd()
    saved_env = os.environ.pop(VARIABLE, None)
    sys.argv = [str(PROGRAM)]
    os.chdir(str(tmp_path))
    error = None
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            for i in range(runs):
                try:
                    runpy.run_path(str(PROGRAM), run_name="__main__")
                except Exception as exc:
                    error = type(exc).__name__
    finally:
        os.chdir(saved_cwd)
        sys.argv = saved_argv
        if saved_env is not None:
            os.environ.update({VARIABLE: saved_env})
    return error


def tree(tmp_path):
    root = tmp_path / "datasets"
    if not root.exists():
        return []
    return sorted(p.relative_to(tmp_path).as_posix() for p in root.rglob("*"))


def describe(path):
    with Image.open(str(path)) as img:
        return [img.format, img.mode, list(img.size), np.array(img).tolist()]


def scenario_gray_png_annotation(tmp_path):
    base = make_layout(tmp_path)
    values = np.array([[0, 1, 2, 3], [252, 253, 254, 255]], dtype=np.uint8)
    Image.fromarray(values).save(str(base / "annotations" / "training" / "g.png"))
    error = run_in(tmp_path)
    return [error, describe(base / "annotations_detectron2" / "training" / "g.png")]


def scenario_rgb_png_annotation(tmp_path):
    base = make_layout(tmp_path)
    values = np.array([[[0, 1, 2], [255, 128, 0]]], dtype=np.uint8)
    Image.fromarray(values).save(str(base / "annotations" / "validation" / "rgb.png"))
    error = run_in(tmp_path)
    return [error, describe(base / "annotations_detectron2" / "validation" / "rgb.png")]


def scenario_palette_png_annotation(tmp_path):
    base = make_layout(tmp_path)
    img = Image.fromarray(np.array([[0, 1], [2, 3]], dtype=np.uint8), mode="P")
    img.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255])
    img.save(str(base / "annotations" / "training" / "pal.png"))
    error = run_in(tmp_path)
    return [error, describe(base / "annotations_detectron2" / "training" / "pal.png")]


def scenario_bmp_annotation(tmp_path):
    base = make_layout(tmp_path)
    values = np.array([[0, 5], [6, 255]], dtype=np.uint8)
    Image.fromarray(values).save(str(base / "annotations" / "training" / "g.bmp"))
    error = run_in(tmp_path)
    return [error, describe(base / "annotations_detectron2" / "training" / "g.bmp")]


def scenario_black_and_white_annotation(tmp_path):
    base = make_layout(tmp_path)
    img = Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8)).convert("1")
    img.save(str(base / "annotations" / "training" / "bw.png"))
    return [run_in(tmp_path), tree(tmp_path)]


def scenario_sixteen_bit_annotation(tmp_path):
    base = make_layout(tmp_path)
    Image.fromarray(np.array([[1, 300]], dtype=np.uint16)).save(
        str(base / "annotations" / "validation" / "wide.png")
    )
    return [run_in(tmp_path), tree(tmp_path)]


def scenario_text_file_among_annotations(tmp_path):
    base = make_layout(tmp_path)
    with open(str(base / "annotations" / "training" / "notes.txt"), "w", encoding="utf-8") as f:
        f.write("not an image")
    return [run_in(tmp_path), tree(tmp_path)]


def scenario_subdirectory_among_annotations(tmp_path):
    base = make_layout(tmp_path)
    (base / "annotations" / "training" / "nested").mkdir()
    return [run_in(tmp_path), tree(tmp_path)]


def scenario_only_training_directory(tmp_path):
    base = base_of(tmp_path)
    (base / "annotations" / "training").mkdir(parents=True)
    Image.fromarray(np.array([[9]], dtype=np.uint8)).save(
        str(base / "annotations" / "training" / "t.png")
    )
    return [run_in(tmp_path), tree(tmp_path)]


def scenario_input_removed_between_two_runs(tmp_path):
    base = make_layout(tmp_path)
    for name in ("keep.png", "gone.png"):
        Image.fromarray(np.array([[3, 0]], dtype=np.uint8)).save(
            str(base / "annotations" / "training" / name)
        )
    first = run_in(tmp_path)
    (base / "annotations" / "training" / "gone.png").unlink()
    second = run_in(tmp_path)
    out = base / "annotations_detectron2" / "training"
    return [first, second, tree(tmp_path), describe(out / "keep.png"), describe(out / "gone.png")]


def scenario_program_run_twice(tmp_path):
    base = make_layout(tmp_path)
    Image.fromarray(np.array([[1, 0, 255]], dtype=np.uint8)).save(
        str(base / "annotations" / "validation" / "v.png")
    )
    error = run_in(tmp_path, runs=2)
    return [error, tree(tmp_path), describe(base / "annotations_detectron2" / "validation" / "v.png")]
