"""Command line of tools/benchmark.py: the --task option and what is refused before a task runs."""

import contextlib
import io
import pathlib
import re
import runpy
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
BENCHMARK = str(REPO_ROOT / "tools" / "benchmark.py")
RAM_LINE = re.compile(r"^Initial RAM Usage: \d+\.\d\d/\d+\.\d\d GB$", re.MULTILINE)


def run_benchmark(args):
    """Run tools/benchmark.py as a program; return what ended it, its stdout and its stderr."""
    out, err = io.StringIO(), io.StringIO()
    old_argv = sys.argv
    sys.argv = [BENCHMARK] + [str(a) for a in args]
    ended = None
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                runpy.run_path(BENCHMARK, run_name="__main__")
            except BaseException as exc:  # noqa: B902
                ended = exc
    finally:
        sys.argv = old_argv
    return ended, out.getvalue(), err.getvalue()


def write_marker_config(tmp_path):
    """A config file that records that it was read, and then stops the task."""
    marker = tmp_path / "config_was_read.txt"
    config = tmp_path / "marker_config.py"
    config.write_text(
        "import pathlib\n"
        "pathlib.Path(%r).write_text('read', encoding='utf-8')\n"
        "raise RuntimeError('marker config stops here')\n" % str(marker),
        encoding="utf-8",
    )
    return config, marker


def squeeze(text):
    return " ".join(text.split())


def test_help_lists_the_four_tasks():
    ended, out, err = run_benchmark(["--help"])
    assert isinstance(ended, SystemExit)
    assert ended.code == 0
    text = squeeze(out)
    assert "--task {train,eval,data,data_advanced}" in text
    assert "--config-file" in text
    assert "--num-gpus" in text
    assert "--eval-only" in text


def test_task_is_required():
    ended, out, err = run_benchmark(["--config-file", "unused.yaml"])
    assert isinstance(ended, SystemExit)
    assert ended.code == 2
    assert "the following arguments are required: --task" in squeeze(err)
    assert out == ""


def test_no_arguments_at_all_reports_missing_task():
    ended, out, err = run_benchmark([])
    assert isinstance(ended, SystemExit)
    assert ended.code == 2
    assert "--task" in err
    assert out == ""


@pytest.mark.parametrize("value", ["bogus", "Train", "DATA", "data-advanced", "", "training"])
def test_unknown_task_is_rejected(value):
    ended, out, err = run_benchmark(["--task", value])
    assert isinstance(ended, SystemExit)
    assert ended.code == 2
    text = squeeze(err)
    assert "argument --task: invalid choice: %r" % value in text
    for name in ("train", "eval", "data", "data_advanced"):
        assert name in text.split("invalid choice:")[1]
    assert out == ""


def test_task_without_value_is_rejected():
    ended, out, err = run_benchmark(["--task"])
    assert isinstance(ended, SystemExit)
    assert ended.code == 2
    assert "argument --task: expected one argument" in squeeze(err)


@pytest.mark.parametrize("task", ["train", "eval", "data", "data_advanced"])
def test_eval_only_flag_is_refused_for_every_task(task, tmp_path):
    config, marker = write_marker_config(tmp_path)
    ended, out, err = run_benchmark(["--task", task, "--eval-only", "--config-file", config])
    assert isinstance(ended, AssertionError)
    # refused before anything is printed or the configuration is read
    assert not marker.exists()
    assert out == ""


@pytest.mark.parametrize(
    "extra",
    [["--num-gpus", "2"], ["--num-gpus", "0"], ["--num-machines", "2"], ["--num-machines", "0"]],
)
def test_eval_task_only_runs_on_one_gpu_of_one_machine(extra, tmp_path):
    config, marker = write_marker_config(tmp_path)
    ended, out, err = run_benchmark(["--task", "eval", "--config-file", config] + extra)
    assert isinstance(ended, AssertionError)
    assert not marker.exists()
    assert "Initial" not in out


def test_eval_task_with_one_gpu_and_one_machine_reads_the_config(tmp_path):
    config, marker = write_marker_config(tmp_path)
    args = ["--task", "eval", "--config-file", config, "--num-gpus", "1", "--num-machines", "1"]
    ended, out, err = run_benchmark(args)
    assert isinstance(ended, RuntimeError)
    assert str(ended) == "marker config stops here"
    assert marker.read_text(encoding="utf-8") == "read"


@pytest.mark.parametrize("task", ["data", "data_advanced"])
def test_data_tasks_print_initial_ram_before_reading_the_config(task, tmp_path):
    config, marker = write_marker_config(tmp_path)
    ended, out, err = run_benchmark(["--task", task, "--config-file", config])
    assert isinstance(ended, RuntimeError)
    assert str(ended) == "marker config stops here"
    assert marker.read_text(encoding="utf-8") == "read"
    assert len(RAM_LINE.findall(out)) == 1
    assert out.count("Initial ") == 1


@pytest.mark.parametrize("task", ["train", "eval"])
def test_model_tasks_do_not_print_initial_ram(task, tmp_path):
    config, marker = write_marker_config(tmp_path)
    ended, out, err = run_benchmark(["--task", task, "--config-file", config])
    assert isinstance(ended, RuntimeError)
    assert str(ended) == "marker config stops here"
    assert marker.read_text(encoding="utf-8") == "read"
    assert "Initial" not in out
    assert "RAM Usage" not in out
