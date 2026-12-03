import logging
import os
import random

import numpy as np
import pytest
import torch

from detectron2.utils.comm import get_rank, get_world_size, synchronize
from detectron2.utils.env import seed_all_rng
from detectron2.utils.memory import retry_if_cuda_oom

OOM_TEXT = "CUDA out of memory. Tried to allocate 20.00 MiB"


# ---------------------------------------------------------------- comm


def test_comm_single_process_defaults():
    # no process group was initialised in this process
    assert get_world_size() == 1
    assert get_rank() == 0
    assert synchronize() is None
    # the answers do not change after a synchronize
    assert get_world_size() == 1
    assert get_rank() == 0
    assert isinstance(get_world_size(), int)
    assert isinstance(get_rank(), int)


# ---------------------------------------------------------------- seed_all_rng


def test_seed_all_rng_seeds_python_numpy_and_torch(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    seed_all_rng(42)
    first = (random.random(), float(np.random.rand()), torch.rand(3, device="cpu").tolist())
    # values of the three generators after seeding each of them with 42
    assert first[0] == pytest.approx(0.6394267984578837, abs=1e-12)
    assert first[1] == pytest.approx(0.3745401188473625, abs=1e-12)
    assert first[2] == pytest.approx([0.8822692632675171, 0.9150039553642273, 0.3828637003898621], abs=1e-6)
    assert os.environ["PYTHONHASHSEED"] == "42"

    # the generators moved on ...
    moved = (random.random(), float(np.random.rand()), torch.rand(3, device="cpu").tolist())
    assert moved != first
    # ... and seeding again with the same value restarts all of them
    seed_all_rng(42)
    again = (random.random(), float(np.random.rand()), torch.rand(3, device="cpu").tolist())
    assert again == first


def test_seed_all_rng_different_seeds_give_different_streams(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    seed_all_rng(0)
    zero = (random.random(), float(np.random.rand()), torch.rand(2, device="cpu").tolist())
    assert os.environ["PYTHONHASHSEED"] == "0"
    seed_all_rng(1)
    one = (random.random(), float(np.random.rand()), torch.rand(2, device="cpu").tolist())
    assert os.environ["PYTHONHASHSEED"] == "1"
    assert zero[0] != one[0]
    assert zero[1] != one[1]
    assert zero[2] != one[2]
    assert zero[0] == pytest.approx(0.8444218515250481, abs=1e-12)
    assert zero[1] == pytest.approx(0.5488135039273248, abs=1e-12)
    assert one[0] == pytest.approx(0.13436424411240122, abs=1e-12)
    assert one[1] == pytest.approx(0.417022004702574, abs=1e-12)


def test_seed_all_rng_without_seed_generates_one_and_logs_it(monkeypatch, caplog):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    with caplog.at_level(logging.INFO, logger="detectron2.utils.env"):
        seed_all_rng()
    records = [r for r in caplog.records if r.name == "detectron2.utils.env"]
    assert len(records) == 1
    assert records[0].levelno == logging.INFO
    prefix = "Using a generated random seed "
    message = records[0].getMessage()
    assert message.startswith(prefix)
    seed = int(message[len(prefix):])
    assert seed >= 0
    assert os.environ["PYTHONHASHSEED"] == str(seed)
    # the logged seed is the one in use: seeding with it replays the stream
    after_generated = (random.random(), float(np.random.rand()))
    seed_all_rng(seed)
    assert (random.random(), float(np.random.rand())) == after_generated


def test_seed_all_rng_with_seed_logs_nothing(monkeypatch, caplog):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    with caplog.at_level(logging.DEBUG, logger="detectron2.utils.env"):
        seed_all_rng(7)
    assert [r for r in caplog.records if r.name == "detectron2.utils.env"] == []
    assert os.environ["PYTHONHASHSEED"] == "7"


# ---------------------------------------------------------------- retry_if_cuda_oom


class FakeDevice:
    def __init__(self, kind):
        self.type = kind


class FakeTensor:
    """Tensor-like argument: has ``.device`` and ``.to``, as the wrapper looks for."""

    def __init__(self, kind, label):
        self.device = FakeDevice(kind)
        self.label = label
        self.moves = []

    def to(self, device=None):
        self.moves.append(device)
        return FakeTensor(device, self.label)


class Failing:
    """Callable that raises the given errors, one per call, then answers."""

    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.errors:
            raise self.errors.pop(0)
        return ("ok", len(self.calls))


def test_retry_returns_result_of_a_single_call_when_nothing_fails():
    func = Failing([])
    wrapped = retry_if_cuda_oom(func)
    assert wrapped(1, 2, key="v") == ("ok", 1)
    assert func.calls == [((1, 2), {"key": "v"})]
    # the wrapper keeps no state: a second call is again one call
    assert wrapped() == ("ok", 2)
    assert len(func.calls) == 2


def test_retry_keeps_name_of_wrapped_function():
    def my_op(x):
        return x + 1

    wrapped = retry_if_cuda_oom(my_op)
    assert wrapped.__name__ == "my_op"
    assert wrapped(1) == 2
    assert wrapped(x=4) == 5


def test_retry_once_after_first_oom_with_same_arguments(caplog):
    func = Failing([RuntimeError(OOM_TEXT)])
    gpu = FakeTensor("cuda", "a")
    with caplog.at_level(logging.INFO, logger="detectron2.utils.memory"):
        result = retry_if_cuda_oom(func)(gpu, 5)
    assert result == ("ok", 2)
    assert len(func.calls) == 2
    # second attempt gets the very arguments again, nothing was moved to the CPU
    assert func.calls[1][0][0].device.type == "cuda"
    assert func.calls[1][0][1] == 5
    assert gpu.moves == []
    assert [r for r in caplog.records if r.name == "detectron2.utils.memory"] == []


def test_retry_third_attempt_moves_cuda_like_arguments_to_cpu(caplog):
    func = Failing([RuntimeError(OOM_TEXT), RuntimeError(OOM_TEXT)])
    gpu_pos = FakeTensor("cuda", "pos")
    gpu_kw = FakeTensor("cuda", "kw")
    cpu_pos = FakeTensor("cpu", "already")
    with caplog.at_level(logging.INFO, logger="detectron2.utils.memory"):
        result = retry_if_cuda_oom(func)(gpu_pos, cpu_pos, 3, "text", t=gpu_kw, n=None)
    assert result == ("ok", 3)
    assert len(func.calls) == 3

    args, kwargs = func.calls[2]
    assert len(args) == 4
    assert sorted(kwargs) == ["n", "t"]
    # cuda-like arguments were converted with .to(device="cpu")
    assert gpu_pos.moves == ["cpu"]
    assert gpu_kw.moves == ["cpu"]
    assert args[0].device.type == "cpu" and args[0].label == "pos"
    assert kwargs["t"].device.type == "cpu" and kwargs["t"].label == "kw"
    # everything else is passed through untouched
    assert cpu_pos.moves == []
    assert args[1].label == "already" and args[1].device.type == "cpu"
    assert args[2] == 3
    assert args[3] == "text"
    assert kwargs["n"] is None

    records = [r for r in caplog.records if r.name == "detectron2.utils.memory"]
    assert len(records) == 1
    assert records[0].levelno == logging.INFO
    assert records[0].getMessage() == "Attempting to copy inputs of {} to CPU due to CUDA OOM".format(
        str(func)
    )


def test_retry_gives_up_after_third_oom():
    errors = [RuntimeError(OOM_TEXT), RuntimeError(OOM_TEXT), RuntimeError(OOM_TEXT + " third")]
    func = Failing(errors)
    with pytest.raises(RuntimeError) as info:
        retry_if_cuda_oom(func)(1)
    assert str(info.value) == OOM_TEXT + " third"
    assert len(func.calls) == 3


def test_retry_does_not_retry_other_runtime_errors():
    func = Failing([RuntimeError("size mismatch")])
    with pytest.raises(RuntimeError) as info:
        retry_if_cuda_oom(func)(1)
    assert str(info.value) == "size mismatch"
    assert len(func.calls) == 1

    # an out-of-memory error first, then another error: the retry's error is raised
    func = Failing([RuntimeError(OOM_TEXT), RuntimeError("other failure")])
    with pytest.raises(RuntimeError) as info:
        retry_if_cuda_oom(func)(1)
    assert str(info.value) == "other failure"
    assert len(func.calls) == 2


def test_retry_does_not_catch_non_runtime_errors_even_with_oom_text():
    func = Failing([ValueError(OOM_TEXT)])
    with pytest.raises(ValueError):
        retry_if_cuda_oom(func)(1)
    assert len(func.calls) == 1


def test_retry_works_with_real_cpu_tensors():
    def add(a, b):
        return a + b

    out = retry_if_cuda_oom(add)(torch.tensor([1, 2], device="cpu"), torch.tensor([3, 4], device="cpu"))
    assert out.tolist() == [4, 6]
