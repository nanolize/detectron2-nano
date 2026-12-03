"""tools/benchmark.py --task data with a lazy (.py) config: what is benchmarked and reported."""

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
    r"|(?P<spawn>After spawning %s$)"
    r"|(?P<round>Iteration (?P<k>\d+) %s$)"
    r"|(?P<startup>Dataloader startup time: \d+\.\d\d seconds$)"
    r"|(?P<result>GPU(?P<gpu>\d+) DataLoader \((?P<gpus>\d+) GPUs x (?P<workers>\d+) workers, "
    r"total bs=(?P<bs>\d+)\): %s$)" % (RAM, RAM, RAM, TIMES),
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
        kind = m.lastgroup if m.lastgroup in ("initial", "spawn", "startup") else None
        if m.group("round") is not None:
            kind = ("round", int(m.group("k")))
        elif m.group("result") is not None:
            numbers = [int(m.group(g)) for g in ("gpu", "gpus", "workers", "bs")]
            kind = ("result",) + tuple(numbers)
        found.append(kind)
    return found


def expected_events(workers, batch_size):
    one_round = ["startup", ("result", 0, 1, workers, batch_size)]
    expected = ["initial", "spawn"] + one_round
    for k in range(10):
        expected += [("round", k)] + one_round
    return expected


def cycle(size, count):
    return [i % size for i in range(count)]


def test_data_task_runs_eleven_rounds_and_reports_each(tmp_path):
    config = write_config(tmp_path, size=5, cyclic_sampler=True)
    out = run_benchmark(["--task", "data", "--config-file", config])

    assert events(out) == expected_events(workers=0, batch_size=2)

    # first round: 1 startup batch + 10 warmup + 250 timed batches of 2 samples;
    # ten more rounds: 1 startup batch + 1 warmup + 250 timed batches of 2 samples.
    # Every round starts the sampler anew.
    expected = cycle(5, 261 * 2)
    for _ in range(10):
        expected += cycle(5, 252 * 2)
    assert len(expected) == 5562
    assert read_log(tmp_path, "mapper.log") == expected
    assert read_log(tmp_path, "dataset.log") == expected


def test_data_task_applies_lazy_overrides_and_default_sampler(tmp_path):
    config = write_config(tmp_path, size=3, cyclic_sampler=False)
    out = run_benchmark(
        ["--task", "data", "--config-file", config, "dataloader.train.total_batch_size=1"]
    )

    assert events(out) == expected_events(workers=0, batch_size=1)

    mapped = read_log(tmp_path, "mapper.log")
    assert len(mapped) == 261 + 10 * 252
    assert read_log(tmp_path, "dataset.log") == mapped
    # without a sampler the samples are drawn from the whole dataset, shuffled epoch by epoch
    assert set(mapped) == {0, 1, 2}
    for start in range(0, 261 - 261 % 3, 3):
        assert sorted(mapped[start : start + 3]) == [0, 1, 2]
