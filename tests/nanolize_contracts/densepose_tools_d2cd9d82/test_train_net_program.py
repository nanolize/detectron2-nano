import contextlib
import io
import os
import runpy
import sys

import pytest


def find_densepose_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.getcwd()]
    while True:
        candidates.append(here)
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    for base in candidates:
        path = os.path.join(base, "projects", "DensePose")
        if os.path.isfile(os.path.join(path, "train_net.py")):
            return path
    raise RuntimeError("projects/DensePose not found")


# One stream for the whole file: the program's logger keeps the standard output
# it met first, as it does in the one process a user runs it in.
STDOUT = io.StringIO()


def run_program(args):
    """Run the program as ``python train_net.py <args>`` and return (exit code, stdout, stderr)."""
    directory = find_densepose_dir()
    old_argv = sys.argv
    old_path = list(sys.path)
    err = io.StringIO()
    start = len(STDOUT.getvalue())
    code = None
    sys.argv = ["train_net.py"] + [str(a) for a in args]
    sys.path.insert(0, directory)
    try:
        with contextlib.redirect_stdout(STDOUT), contextlib.redirect_stderr(err):
            try:
                runpy.run_path(os.path.join(directory, "train_net.py"), run_name="__main__")
            except SystemExit as exc:
                code = exc.code
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
    return code, STDOUT.getvalue()[start:], err.getvalue()


@pytest.fixture(autouse=True)
def fixed_terminal_width(monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")


def test_help_lists_the_training_options():
    code, out, err = run_program(["--help"])
    assert code == 0
    assert out.startswith("usage: train_net.py [-h] [--config-file FILE]")
    for text in ["--config-file FILE", "--resume", "--eval-only", "--num-gpus NUM_GPUS",
                 "--num-machines NUM_MACHINES", "--machine-rank MACHINE_RANK",
                 "--dist-url DIST_URL"]:
        assert text in out
    assert err == ""


def test_num_gpus_must_be_an_integer():
    code, out, err = run_program(["--num-gpus", "x"])
    assert code == 2
    assert "argument --num-gpus: invalid int value: 'x'" in err


def test_missing_config_file_is_refused(tmp_path):
    missing = tmp_path / "missing.yaml"
    with pytest.raises(AssertionError) as info:
        run_program(["--config-file", missing, "OUTPUT_DIR", tmp_path / "out"])
    assert str(missing) in str(info.value)
    assert not (tmp_path / "out").exists()


def test_eval_only_run_sets_up_the_output_directory(tmp_path):
    config = os.path.join(
        find_densepose_dir(), "configs", "quick_schedules",
        "densepose_rcnn_R_50_FPN_instant_test.yaml",
    )
    output = tmp_path / "out"
    code, out, err = run_program(
        ["--eval-only", "--config-file", config, "MODEL.DEVICE", "cpu", "MODEL.WEIGHTS", "",
         "OUTPUT_DIR", output, "DATASETS.TEST", "()"]
    )
    assert code is None
    assert "Command Line Args: Namespace(" in out
    assert "eval_only=True" in out
    assert (output / "config.yaml").is_file()
    assert (output / "log.txt").is_file()
    text = (output / "config.yaml").read_text(encoding="utf-8")
    assert "OUTPUT_DIR: %s" % output in text
    assert "DEVICE: cpu" in text
    # the DensePose options are part of the configuration the program set up
    assert "DENSEPOSE_ON: true" in text
