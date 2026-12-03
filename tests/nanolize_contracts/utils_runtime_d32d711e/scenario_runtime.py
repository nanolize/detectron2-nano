import logging
import os
import random
import re

import numpy as np
import torch

from detectron2.utils.comm import get_rank, get_world_size, synchronize
from detectron2.utils.env import seed_all_rng
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import setup_logger
from detectron2.utils.memory import retry_if_cuda_oom
from detectron2.utils.registry import Registry, locate

STAMP = re.compile(r"\d\d/\d\d \d\d:\d\d:\d\d")
OOM = "CUDA out of memory. Tried to allocate 2.00 MiB"


class Dev:
    def __init__(self, kind):
        self.type = kind


class Tensorish:
    def __init__(self, kind, label):
        self.device = Dev(kind)
        self.label = label

    def to(self, device=None):
        return Tensorish(device, self.label + "->" + str(device))


class Flaky:
    def __init__(self, errors):
        self.errors = list(errors)
        self.seen = []

    def __call__(self, *args, **kwargs):
        shown = [getattr(a, "label", a) for a in args]
        shown_kw = sorted((k, getattr(v, "label", v)) for k, v in kwargs.items())
        self.seen.append([shown, shown_kw])
        if self.errors:
            raise self.errors.pop(0)
        return len(self.seen)


def seeded(seed):
    before = os.environ.get("PYTHONHASHSEED")
    try:
        seed_all_rng(seed)
        return [
            round(random.random(), 12),
            round(float(np.random.rand()), 12),
            [round(v, 5) for v in torch.rand(3, device="cpu").tolist()],
            int(torch.randint(0, 1000, (1,), device="cpu")),
            os.environ.get("PYTHONHASHSEED"),
        ]
    finally:
        if before is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ.update({"PYTHONHASHSEED": before})


def file_lines(path):
    with PathManager.open(path, "r", encoding="utf-8", newline="") as f:
        return [STAMP.sub("<time>", line) for line in f.read().split("\n")]


# ---------------------------------------------------------------- locate


def scenario_locate_empty_name():
    return repr(locate(""))


def scenario_locate_module_constant_math_pi():
    return locate("math.pi")


def scenario_locate_module_name_only():
    return locate("os.path").__name__ == os.path.__name__


def scenario_locate_unknown_top_level_module():
    return locate("nzrt_no_such_module")


def scenario_locate_unknown_attribute_of_known_module():
    return locate("collections.nzrt_no_such_name")


def scenario_locate_attribute_below_a_function():
    return locate("builtins.len.nzrt_missing")


def scenario_registry_of_located_builtins_repr():
    reg = Registry("LOCATED")
    for name in ["builtins.len", "builtins.dict", "builtins.sorted"]:
        reg.register(locate(name))
    return repr(reg)


def scenario_registry_of_located_builtins_names_and_lookup():
    reg = Registry("LOCATED")
    reg.register(locate("builtins.abs"))
    reg.register()(locate("builtins.max"))
    return [[name for name, obj in reg], "abs" in reg, "min" in reg, reg.get("abs")(-3), reg.get("max")(1, 2)]


def scenario_registry_register_located_object_twice():
    reg = Registry("TWICE")
    reg.register(locate("builtins.len"))
    reg.register(locate("builtins.len"))


def scenario_registry_get_name_never_registered():
    reg = Registry("LOOKUP")
    reg.register(locate("builtins.len"))
    return reg.get("dict")


# ---------------------------------------------------------------- comm, env


def scenario_comm_without_process_group():
    return [get_world_size(), get_rank(), synchronize(), get_world_size(), get_rank()]


def scenario_seed_all_rng_seed_123():
    return seeded(123)


def scenario_seed_all_rng_seed_zero():
    return seeded(0)


def scenario_seed_all_rng_same_seed_twice_then_other():
    return [seeded(5) == seeded(5), seeded(5) == seeded(6)]


# ---------------------------------------------------------------- retry_if_cuda_oom


def scenario_retry_no_failure_passes_arguments_through():
    func = Flaky([])
    result = retry_if_cuda_oom(func)(Tensorish("cuda", "g"), 1, k=Tensorish("cuda", "h"))
    return [result, func.seen]


def scenario_retry_one_oom_then_success():
    func = Flaky([RuntimeError(OOM)])
    result = retry_if_cuda_oom(func)(Tensorish("cuda", "g"), 1, k=Tensorish("cpu", "c"))
    return [result, func.seen]


def scenario_retry_two_ooms_then_cpu_attempt():
    func = Flaky([RuntimeError(OOM), RuntimeError(OOM)])
    result = retry_if_cuda_oom(func)(
        Tensorish("cuda", "g"), Tensorish("cpu", "c"), 7, "s", None, k=Tensorish("cuda", "h"), n=2
    )
    return [result, func.seen]


def scenario_retry_three_ooms():
    func = Flaky([RuntimeError(OOM + " (1)"), RuntimeError(OOM + " (2)"), RuntimeError(OOM + " (3)")])
    return retry_if_cuda_oom(func)(1)


def scenario_retry_oom_text_without_trailing_space():
    func = Flaky([RuntimeError("CUDA out of memory."), RuntimeError(OOM)])
    try:
        retry_if_cuda_oom(func)(1)
    except RuntimeError as e:
        return [str(e), len(func.seen)]
    return ["no error", len(func.seen)]


def scenario_retry_oom_text_in_the_middle_of_message():
    func = Flaky([RuntimeError("RuntimeError: CUDA out of memory. Tried"), RuntimeError("boom")])
    try:
        retry_if_cuda_oom(func)(1)
    except RuntimeError as e:
        return [str(e), len(func.seen)]
    return ["no error", len(func.seen)]


def scenario_retry_memory_error_is_not_retried():
    func = Flaky([MemoryError(OOM)])
    try:
        retry_if_cuda_oom(func)(1)
    except MemoryError as e:
        return [str(e), len(func.seen)]
    return ["no error", len(func.seen)]


def scenario_retry_wrapper_metadata():
    def resize_op(x, scale=2):
        return x * scale

    wrapped = retry_if_cuda_oom(resize_op)
    return [wrapped.__name__, wrapped.__qualname__.split(".")[-1], wrapped(3), wrapped(3, scale=5)]


# ---------------------------------------------------------------- setup_logger


def scenario_setup_logger_directory_output_file_lines(tmp_path):
    logger = setup_logger(str(tmp_path / "out"), name="nzsc_dir", color=False, configure_stdout=False)
    logger.debug("debug line")
    logger.info("info %s", "line")
    logging.getLogger("nzsc_dir.child.leaf").error("error line")
    logger.critical("critical line")
    for handler in logger.handlers:
        handler.flush()
    return [sorted(PathManager.ls(str(tmp_path / "out"))), file_lines(str(tmp_path / "out" / "log.txt"))]


def scenario_setup_logger_rank_two_log_file_name(tmp_path):
    logger = setup_logger(str(tmp_path / "w" / "train.log"), 2, name="nzsc_rank", color=False)
    logger.warning("from rank two")
    for handler in logger.handlers:
        handler.flush()
    names = sorted(PathManager.ls(str(tmp_path / "w")))
    return [names, file_lines(str(tmp_path / "w" / names[0]))]


def scenario_setup_logger_output_with_other_suffix_is_directory(tmp_path):
    logger = setup_logger(str(tmp_path / "run.json"), name="nzsc_suffix", color=False, configure_stdout=False)
    logger.info("where")
    for handler in logger.handlers:
        handler.flush()
    return [
        PathManager.isdir(str(tmp_path / "run.json")),
        sorted(PathManager.ls(str(tmp_path / "run.json"))),
        file_lines(str(tmp_path / "run.json" / "log.txt")),
    ]


def scenario_setup_logger_same_call_twice_one_line_per_record(tmp_path):
    target = str(tmp_path / "twice.txt")
    first = setup_logger(target, name="nzsc_twice", color=False, configure_stdout=False)
    second = setup_logger(target, name="nzsc_twice", color=False, configure_stdout=False)
    second.info("once")
    for handler in first.handlers:
        handler.flush()
    return [first.name, second.name, file_lines(target)]


def scenario_setup_logger_logger_attributes():
    plain = setup_logger(name="nzsc_attrs", configure_stdout=False)
    prop = setup_logger(name="nzsc_attrs_prop", configure_stdout=False, enable_propagation=True)
    worker = setup_logger(None, 1, name="nzsc_attrs_worker")
    return [
        [plain.name, plain.level, plain.propagate],
        [prop.name, prop.level, prop.propagate],
        [worker.name, worker.level, worker.propagate],
    ]
