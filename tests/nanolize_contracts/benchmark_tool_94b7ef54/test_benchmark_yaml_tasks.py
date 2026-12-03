"""tools/benchmark.py with a yaml config: the train, eval and data tasks on a tiny probe model."""

import contextlib
import io
import pathlib
import re
import runpy
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from detectron2.data import DatasetCatalog
from detectron2.modeling import META_ARCH_REGISTRY

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
BENCHMARK = str(REPO_ROOT / "tools" / "benchmark.py")

# One sink for every run of this file: the program's logger keeps the stream it was first given.
STDOUT = io.StringIO()
CALLS = []

NUM = r"[0-9][0-9.e+-]*"
TIMES = r"avg=\d+\.\d it/s, p1=%ss, p5=%ss, p95=%ss, p99=%ss\." % (NUM, NUM, NUM, NUM)


@META_ARCH_REGISTRY.register()
class NanolizeBenchmarkProbeArch(torch.nn.Module):
    """A model of one weight; its training loss is the weight itself."""

    def __init__(self, cfg):
        super().__init__()
        self.register_parameter("weight", torch.nn.Parameter(torch.ones(1)))

    def forward(self, batched_inputs):
        CALLS.append(
            {
                "training": self.training,
                "grad": torch.is_grad_enabled(),
                "weight": float(self.weight.detach()[0]),
                "ids": [d["image_id"] for d in batched_inputs],
                "shapes": [tuple(d["image"].shape) for d in batched_inputs],
            }
        )
        if self.training:
            return {"loss_probe": self.weight.sum()}
        return [{} for _ in batched_inputs]


@pytest.fixture
def probe(tmp_path):
    """Six tiny images registered as a dataset, and a yaml config that uses them on the CPU."""
    dicts = []
    for i in range(6):
        path = tmp_path / ("image%d.png" % i)
        Image.fromarray(np.full((6, 8, 3), 10 * i, dtype=np.uint8)).save(str(path))
        dicts.append({"file_name": str(path), "height": 6, "width": 8, "image_id": i})
    name = "nanolize_benchmark_probe_" + tmp_path.name
    DatasetCatalog.register(name, lambda: [dict(d) for d in dicts])
    config = tmp_path / "probe.yaml"
    config.write_text(
        "VERSION: 2\n"
        "MODEL:\n"
        "  META_ARCHITECTURE: NanolizeBenchmarkProbeArch\n"
        "  DEVICE: cpu\n"
        "  WEIGHTS: ''\n"
        "DATASETS:\n"
        "  TRAIN: ('%s',)\n"
        "  TEST: ('%s',)\n"
        "DATALOADER:\n"
        "  FILTER_EMPTY_ANNOTATIONS: False\n"
        "  NUM_WORKERS: 0\n"
        "INPUT:\n"
        "  MIN_SIZE_TRAIN: (0,)\n"
        "  MIN_SIZE_TEST: 0\n"
        "SOLVER:\n"
        "  IMS_PER_BATCH: 2\n"
        "  BASE_LR: 0.5\n"
        "  MOMENTUM: 0.0\n"
        "  WEIGHT_DECAY: 0.0\n"
        "OUTPUT_DIR: '%s'\n" % (name, name, tmp_path / "output"),
        encoding="utf-8",
    )
    del CALLS[:]
    yield config
    DatasetCatalog.remove(name)
    del CALLS[:]


def run_benchmark(args):
    """Run tools/benchmark.py as a program and return what it wrote to standard output."""
    start = len(STDOUT.getvalue())
    old_argv = sys.argv
    sys.argv = [BENCHMARK] + [str(a) for a in args]
    try:
        with contextlib.redirect_stdout(STDOUT), contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(BENCHMARK, run_name="__main__")
    finally:
        sys.argv = old_argv
    return STDOUT.getvalue()[start:]


def printed_losses(out):
    found = re.findall(r" iter: (\d+)  total_loss: (\S+) ", out)
    return [(int(it), float(loss)) for it, loss in found]


def test_eval_task_warms_up_then_times_300_inferences(probe):
    out = run_benchmark(["--task", "eval", "--config-file", probe])

    # 5 warmup calls on the first five batches, then 300 calls cycling over all six batches
    assert len(CALLS) == 305
    assert [c["ids"] for c in CALLS[:5]] == [[0], [1], [2], [3], [4]]
    assert [c["ids"] for c in CALLS[5:]] == [[i % 6] for i in range(300)]
    assert all(c["training"] is False for c in CALLS)
    assert all(c["grad"] is False for c in CALLS)
    assert all(c["weight"] == 1.0 for c in CALLS)
    assert all(c["shapes"] == [(3, 6, 8)] for c in CALLS)

    assert len(re.findall(r"Model:\nNanolizeBenchmarkProbeArch\(\)$", out, re.MULTILINE)) == 1
    assert len(re.findall(r"300 iters in %s seconds\.$" % NUM, out, re.MULTILINE)) == 1
    assert out.index("NanolizeBenchmarkProbeArch()") < out.index("300 iters in")
    assert "RAM Usage" not in out


def test_train_task_runs_399_steps_at_learning_rate_0_001(probe, tmp_path):
    # the config's learning rate is replaced by 0.001
    out = run_benchmark(["--task", "train", "--config-file", probe])

    assert len(CALLS) == 399
    assert all(c["training"] is True for c in CALLS)
    assert all(c["grad"] is True for c in CALLS)
    assert [c["weight"] for c in CALLS] == pytest.approx(
        [1.0 - 0.001 * k for k in range(399)], abs=1e-4
    )
    # batches of SOLVER.IMS_PER_BATCH training images; the first 100 batches are replayed
    assert all(len(c["ids"]) == 2 and set(c["ids"]) <= set(range(6)) for c in CALLS)
    assert all(c["shapes"] == [(3, 6, 8), (3, 6, 8)] for c in CALLS)
    assert [c["ids"] for c in CALLS[100:]] == [c["ids"] for c in CALLS[:299]]
    assert {i for c in CALLS for i in c["ids"]} == set(range(6))

    # metrics are printed every 20 iterations up to iteration 399: the median loss of the window
    losses = printed_losses(out)
    assert [it for it, loss in losses] == list(range(19, 400, 20))
    assert losses[0][1] == pytest.approx(0.991, abs=2e-4)
    for m in range(2, 21):
        assert losses[m - 1][1] == pytest.approx(1.0 - 0.001 * (20 * m - 11.5), abs=2e-4)
    assert len(re.findall(r"Model:\nNanolizeBenchmarkProbeArch\(\)$", out, re.MULTILINE)) == 1
    assert "RAM Usage" not in out

    # the last iteration is profiled into OUTPUT_DIR
    written = [p for p in (tmp_path / "output").rglob("*") if p.is_file()]
    assert len(written) >= 1
    assert any("iter399" in str(p.relative_to(tmp_path)) for p in written)


def test_train_task_lets_command_line_options_override_the_learning_rate(probe):
    out = run_benchmark(["--task", "train", "--config-file", probe, "SOLVER.BASE_LR", "0.01"])

    assert len(CALLS) == 399
    assert [c["weight"] for c in CALLS] == pytest.approx(
        [1.0 - 0.01 * k for k in range(399)], abs=1e-3
    )
    losses = printed_losses(out)
    assert [it for it, loss in losses] == list(range(19, 400, 20))
    assert losses[-1][1] == pytest.approx(1.0 - 0.01 * (20 * 20 - 11.5), abs=2e-3)


def test_data_task_with_yaml_config_reports_batch_size_and_workers(probe):
    out = run_benchmark(["--task", "data", "--config-file", probe, "SOLVER.IMS_PER_BATCH", "3"])

    ram = r"RAM Usage: \d+\.\d\d/\d+\.\d\d GB$"
    assert len(re.findall(r"^Initial " + ram, out, re.MULTILINE)) == 1
    assert len(re.findall(r"After spawning " + ram, out, re.MULTILINE)) == 1
    rounds = re.findall(r"Iteration (\d+) " + ram, out, re.MULTILINE)
    assert [int(k) for k in rounds] == list(range(10))
    assert len(re.findall(r"Dataloader startup time: \d+\.\d\d seconds$", out, re.MULTILINE)) == 11
    result = r"GPU0 DataLoader \(1 GPUs x 0 workers, total bs=3\): %s$" % TIMES
    assert len(re.findall(result, out, re.MULTILINE)) == 11
    assert out.count("GPU0 DataLoader") == 11
    # the data task builds no model
    assert CALLS == []
    assert "NanolizeBenchmarkProbeArch" not in out


def test_data_advanced_task_with_yaml_config(probe):
    out = run_benchmark(["--task", "data_advanced", "--config-file", probe])

    for label in (
        r"Dataset Alone",
        r"Single Process Mapper \(sec/sample\)",
        r"DataLoader \(0 workers, bs=2\)",
        r"DataLoader \(1 workers, bs=2\)",
        r"DataLoader \(0 workers, bs=2\) w/o comm",
    ):
        assert len(re.findall(label + ": " + TIMES + "$", out, re.MULTILINE)) == 1, label
    assert out.count("DataLoader (") == 3
    assert "GPU0" not in out
    assert CALLS == []
