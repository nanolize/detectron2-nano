"""Tests of the program tools/lazyconfig_train_net.py, run the way a user runs it."""
import os
import runpy
import sys

import pytest

from detectron2.config import LazyConfig

PROGRAM = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "tools",
    "lazyconfig_train_net.py",
)

CONFIG = """\
import torch

from detectron2.config import LazyCall as L

model = L(torch.nn.Linear)(in_features=2, out_features=1)
dataloader = dict(train=None)
train = dict(output_dir="", init_checkpoint="", device="cpu", max_iter=2)
"""


def run_program(argv):
    saved = sys.argv
    sys.argv = [PROGRAM] + [str(a) for a in argv]
    try:
        runpy.run_path(PROGRAM, run_name="__main__")
    finally:
        sys.argv = saved


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "tiny_lazy.py"
    path.write_text(CONFIG, encoding="utf-8")
    return str(path)


def test_eval_only_without_evaluator_prints_none_and_saves_config(tmp_path, capsys, config_file):
    out = tmp_path / "out"
    run_program(
        [
            "--eval-only",
            "--config-file",
            config_file,
            "train.output_dir={}".format(out),
            "model.out_features=3",
        ]
    )
    stdout = capsys.readouterr().out
    assert "None" in stdout.splitlines()
    # unlike the yacs programs, this one does not echo its arguments itself
    assert "Command Line Args" not in stdout
    saved = LazyConfig.load(str(out / "config.yaml"))
    assert saved.train.output_dir == str(out)
    assert saved.train.device == "cpu"
    assert saved.train.max_iter == 2
    assert saved.model.in_features == 2
    assert saved.model.out_features == 3
    assert (out / "log.txt").is_file()


def test_help_names_the_program_and_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        run_program(["--help"])
    assert excinfo.value.code == 0
    stdout = capsys.readouterr().out
    assert "$ {} --num-gpus 8 --config-file cfg.yaml".format(PROGRAM) in stdout
    assert "--eval-only" in stdout
    assert "perform evaluation only" in stdout
    assert "path to config file" in stdout


def test_non_integer_machine_rank_exits_with_status_two(capsys):
    with pytest.raises(SystemExit) as excinfo:
        run_program(["--machine-rank", "first"])
    assert excinfo.value.code == 2
    assert "--machine-rank" in capsys.readouterr().err


def test_config_file_that_is_neither_python_nor_yaml_is_rejected(tmp_path):
    path = tmp_path / "config.txt"
    path.write_text("model = 1\n", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        run_program(["--config-file", str(path)])
    assert str(excinfo.value) == "Config file {} has to be a python or yaml file.".format(path)
