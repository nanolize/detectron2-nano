"""Inputs to the command line of tools/benchmark.py; each function gives one."""

import contextlib
import io
import pathlib
import runpy
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
BENCHMARK = str(REPO_ROOT / "tools" / "benchmark.py")


def write_marker_config(tmp_path):
    marker = tmp_path / "config_was_read.txt"
    config = tmp_path / "marker_config.py"
    config.write_text(
        "import pathlib\n"
        "pathlib.Path(%r).write_text('read', encoding='utf-8')\n"
        "raise RuntimeError('marker config stops here')\n" % str(marker),
        encoding="utf-8",
    )
    return config, marker


def run_benchmark(args):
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
    summary = {
        "ended": type(ended).__name__,
        "initial_ram_lines": out.getvalue().count("Initial RAM"),
    }
    if isinstance(ended, SystemExit):
        summary["exit_code"] = ended.code
    return summary


def scenario_task_option_abbreviated_as_tas(tmp_path):
    config, marker = write_marker_config(tmp_path)
    summary = run_benchmark(["--tas", "data", "--config-file", config])
    summary["config_read"] = marker.exists()
    return summary


def scenario_task_given_twice_last_one_eval_with_two_gpus(tmp_path):
    config, marker = write_marker_config(tmp_path)
    args = ["--task", "data", "--task", "eval", "--num-gpus", "2", "--config-file", config]
    summary = run_benchmark(args)
    summary["config_read"] = marker.exists()
    return summary


def scenario_task_given_twice_last_one_data(tmp_path):
    config, marker = write_marker_config(tmp_path)
    summary = run_benchmark(["--task", "eval", "--task", "data", "--config-file", config])
    summary["config_read"] = marker.exists()
    return summary


def scenario_task_value_with_equals_sign(tmp_path):
    config, marker = write_marker_config(tmp_path)
    summary = run_benchmark(["--task=data_advanced", "--config-file", config])
    summary["config_read"] = marker.exists()
    return summary


def scenario_task_value_with_trailing_space():
    return run_benchmark(["--task", "data "])


def scenario_train_task_with_eval_only_flag(tmp_path):
    config, marker = write_marker_config(tmp_path)
    summary = run_benchmark(["--task", "train", "--eval-only", "--config-file", config])
    summary["config_read"] = marker.exists()
    return summary
