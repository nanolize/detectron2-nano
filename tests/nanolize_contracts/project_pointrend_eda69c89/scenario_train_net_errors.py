"""Inputs that projects/PointRend/train_net.py refuses before it sets a run up."""
import contextlib
import io
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROGRAM = str(ROOT / "projects" / "PointRend" / "train_net.py")
CONFIGS = ROOT / "projects" / "PointRend" / "configs"
INSTANCE = str(CONFIGS / "InstanceSegmentation" / "pointrend_rcnn_R_50_FPN_1x_coco.yaml")


def run_program(args):
    out = io.StringIO()
    old_argv = sys.argv
    sys.argv = [PROGRAM] + [str(a) for a in args]
    try:
        with contextlib.redirect_stdout(out):
            try:
                runpy.run_path(PROGRAM, run_name="__main__")
            except SystemExit as exc:
                return "SystemExit", str(exc.code)
            except Exception as exc:
                return type(exc).__name__, str(exc)
    finally:
        sys.argv = old_argv
    return "finished", ""


def scenario_unknown_point_head_option(tmp_path):
    kind, text = run_program(
        ["--config-file", INSTANCE, "OUTPUT_DIR", tmp_path / "out", "MODEL.POINT_HEAD.BOGUS", "1"]
    )
    return [kind, text, (tmp_path / "out").exists()]


def scenario_unknown_implicit_pointrend_option(tmp_path):
    kind, text = run_program(
        [
            "--config-file",
            INSTANCE,
            "OUTPUT_DIR",
            tmp_path / "out",
            "MODEL.IMPLICIT_POINTREND.BOGUS",
            "1",
        ]
    )
    return [kind, text, (tmp_path / "out").exists()]


def scenario_point_head_option_of_wrong_type(tmp_path):
    kind, text = run_program(
        [
            "--config-file",
            INSTANCE,
            "OUTPUT_DIR",
            tmp_path / "out",
            "MODEL.POINT_HEAD.TRAIN_NUM_POINTS",
            "many",
        ]
    )
    return [kind, (tmp_path / "out").exists()]


def scenario_help_option():
    kind, text = run_program(["--help"])
    return [kind, text]
