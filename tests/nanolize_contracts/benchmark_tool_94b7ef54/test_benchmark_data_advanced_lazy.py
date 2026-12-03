"""tools/benchmark.py --task data_advanced with a lazy (.py) config: what is benchmarked and reported."""

import contextlib
import io
import pathlib
import re
import runpy
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
BENCHMARK = str(REPO_ROOT / "tools" / "benchmark.py")

# One sink for every run of this file: the program's logger keeps the stream it was first given.
STDOUT = io.StringIO()

NUM = r"[0-9][0-9.e+-]*"
RAM = r"RAM Usage: \d+\.\d\d/\d+\.\d\d GB"
TIMES = r"avg=\d+\.\d it/s, p1=%ss, p5=%ss, p95=%ss, p99=%ss\." % (NUM, NUM, NUM, NUM)
EVENTS = re.compile(
    r"(?P<initial>^Initial %s$)"
    r"|(?P<dataset>Dataset Alone: %s$)"
    r"|(?P<mapper>Single Process Mapper \(sec/sample\): %s$)"
    r"|(?P<loader>DataLoader \((?P<workers>\d+) workers, bs=(?P<bs>\d+)\)(?P<ipc> w/o comm)?: %s$)"
    % (RAM, TIMES, TIMES, TIMES),
    re.MULTILINE,
)

CONFIG = """
import os

from torch.utils.data import Sampler

from detectron2.config import LazyCall as L

MAIN_PID = os.getpid()
LOG_DIR = %(log_dir)r
SIZE = %(size)d


def record(name, value):
    if os.getpid() == MAIN_PID:
        with open(os.path.join(LOG_DIR, name), "a", encoding="utf-8") as f:
            f.write("%%d\\n" %% value)


class Samples:
    def __len__(self):
        return SIZE

    def __getitem__(self, idx):
        record("dataset.log", idx)
        return {"width": 4, "height": 3, "idx": int(idx)}


class Cycle(Sampler):
    def __iter__(self):
        while True:
            yield from range(SIZE)


def make_dataset():
    return Samples()


def make_sampler():
    return Cycle()


def make_mapper():
    def mapper(sample):
        record("mapper.log", sample["idx"])
        return dict(sample, mapped=True)

    return mapper


def train_loader(**kwargs):
    raise RuntimeError("the benchmark must not build this loader")


dataloader = dict(
    train=L(train_loader)(
        dataset=L(make_dataset)(),
        mapper=L(make_mapper)(),
        %(sampler)s
        total_batch_size=2,
        num_workers=0,
    )
)
"""


def write_config(tmp_path, size, cyclic_sampler):
    config = tmp_path / "probe_config.py"
    sampler = "sampler=L(make_sampler)()," if cyclic_sampler else ""
    text = CONFIG % {"log_dir": str(tmp_path), "size": size, "sampler": sampler}
    config.write_text(text, encoding="utf-8")
    return config


def read_log(tmp_path, name):
    path = tmp_path / name
    if not path.exists():
        return []
    return [int(line) for line in path.read_text(encoding="utf-8").split()]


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


def events(out):
    found = []
    for m in EVENTS.finditer(out):
        kind = m.lastgroup
        if m.group("loader") is not None:
            name = "loader" if m.group("ipc") is None else "loader without communication"
            kind = (name, int(m.group("workers")), int(m.group("bs")))
        found.append(kind)
    return found


def cycle(size, count):
    return [i % size for i in range(count)]


def assert_only_advanced_reports(out):
    # one process: the distributed benchmark and the RAM reports of the data task are not run
    assert "GPU0" not in out
    assert "Dataloader startup time" not in out
    assert "After spawning" not in out
    assert "Iteration " not in out
    assert "Rerun" not in out


def test_data_advanced_without_workers(tmp_path):
    config = write_config(tmp_path, size=5, cyclic_sampler=True)
    out = run_benchmark(["--task", "data_advanced", "--config-file", config])

    assert events(out) == [
        "initial",
        "dataset",
        "mapper",
        ("loader", 0, 2),
        ("loader", 1, 2),
        ("loader without communication", 0, 2),
    ]
    assert_only_advanced_reports(out)

    # dataset alone: 5 warmup + 100 samples, not mapped; mapper: 5 warmup + 100 samples;
    # loader in this process: 10 warmup + 100 batches of 2; the same again without communication.
    # The loader with one worker reads in another process, which the logs leave out.
    assert read_log(tmp_path, "dataset.log") == (
        cycle(5, 105) + cycle(5, 105) + cycle(5, 220) + cycle(5, 220)
    )
    assert read_log(tmp_path, "mapper.log") == cycle(5, 105) + cycle(5, 220) + cycle(5, 220)


def test_data_advanced_with_one_worker_adds_no_third_loader(tmp_path):
    config = write_config(tmp_path, size=5, cyclic_sampler=True)
    out = run_benchmark(
        ["--task", "data_advanced", "--config-file", config, "dataloader.train.num_workers=1"]
    )

    assert events(out) == [
        "initial",
        "dataset",
        "mapper",
        ("loader", 0, 2),
        ("loader", 1, 2),
        ("loader without communication", 1, 2),
    ]
    assert_only_advanced_reports(out)
    assert read_log(tmp_path, "dataset.log") == cycle(5, 105) + cycle(5, 105) + cycle(5, 220)
    assert read_log(tmp_path, "mapper.log") == cycle(5, 105) + cycle(5, 220)


def test_data_advanced_with_two_workers_and_larger_batch(tmp_path):
    config = write_config(tmp_path, size=5, cyclic_sampler=True)
    out = run_benchmark(
        [
            "--task",
            "data_advanced",
            "--config-file",
            config,
            "dataloader.train.num_workers=2",
            "dataloader.train.total_batch_size=4",
        ]
    )

    assert events(out) == [
        "initial",
        "dataset",
        "mapper",
        ("loader", 0, 4),
        ("loader", 1, 4),
        ("loader", 2, 4),
        ("loader without communication", 2, 4),
    ]
    assert_only_advanced_reports(out)
    assert read_log(tmp_path, "dataset.log") == cycle(5, 105) + cycle(5, 105) + cycle(5, 440)
    assert read_log(tmp_path, "mapper.log") == cycle(5, 105) + cycle(5, 440)
