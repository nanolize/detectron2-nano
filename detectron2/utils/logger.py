import atexit
import functools
import logging
import os
import sys
import time
from collections import Counter
import torch
from tabulate import tabulate
from termcolor import colored

from detectron2.utils.file_io import PathManager

__all__ = ["setup_logger", "log_first_n", "log_every_n", "log_every_n_seconds"]

D2_LOG_BUFFER_SIZE_KEY: str = "D2_LOG_BUFFER_SIZE"

DEFAULT_LOG_BUFFER_SIZE: int = 1024 * 1024  # bytes


class _ColorfulFormatter(logging.Formatter):
    def __init__(self, *args, **kwargs):
        self._root_name = kwargs.pop("root_name") + "."
        abbrev = kwargs.pop("abbrev_name", "")
        self._abbrev_name = abbrev + "." if abbrev else abbrev
        super().__init__(*args, **kwargs)

    def formatMessage(self, record):
        record.name = record.name.replace(self._root_name, self._abbrev_name)
        log = super().formatMessage(record)
        if record.levelno == logging.WARNING:
            return colored("WARNING", "red", attrs=["blink"]) + " " + log
        if record.levelno in (logging.ERROR, logging.CRITICAL):
            return colored("ERROR", "red", attrs=["blink", "underline"]) + " " + log
        return log


# Cached so that repeated calls with the same arguments do not add handlers again.
@functools.lru_cache()
def setup_logger(
    output=None,
    distributed_rank=0,
    *,
    color=True,
    name="detectron2",
    abbrev_name=None,
    enable_propagation: bool = False,
    configure_stdout: bool = True
):
    """
    Sets the logger `name` to DEBUG. Rank 0 logs to stdout; every rank logs to `output` if
    given: that file if it ends with .txt or .log, else `output/log.txt` (plus `.rank{N}`
    on rank N > 0). `abbrev_name` replaces the root name in the colored stdout lines
    ("d2" for detectron2 by default).
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = enable_propagation

    if abbrev_name is None:
        abbrev_name = "d2" if name == "detectron2" else name

    datefmt = "%m/%d %H:%M:%S"
    plain_formatter = logging.Formatter(
        "[%(asctime)s] %(name)s %(levelname)s: %(message)s", datefmt=datefmt
    )

    def add_handler(stream, formatter):
        handler = logging.StreamHandler(stream)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    if configure_stdout and distributed_rank == 0:
        formatter = plain_formatter
        if color:
            formatter = _ColorfulFormatter(
                colored("[%(asctime)s %(name)s]: ", "green") + "%(message)s",
                datefmt=datefmt,
                root_name=name,
                abbrev_name=str(abbrev_name),
            )
        add_handler(sys.stdout, formatter)

    if output is not None:
        filename = output if output.endswith((".txt", ".log")) else os.path.join(output, "log.txt")
        if distributed_rank > 0:
            filename += ".rank{}".format(distributed_rank)
        PathManager.mkdirs(os.path.dirname(filename))
        add_handler(_cached_log_stream(filename), plain_formatter)

    return logger


# One stream per file name, so that several loggers can write to the same file.
@functools.lru_cache(maxsize=None)
def _cached_log_stream(filename):
    io = PathManager.open(filename, "a", buffering=_get_log_stream_buffer_size(filename))
    atexit.register(io.close)
    return io


def _get_log_stream_buffer_size(filename: str) -> int:
    if "://" not in filename:
        return -1
    # Remote files get a large buffer to avoid many small writes.
    return int(os.environ.get(D2_LOG_BUFFER_SIZE_KEY, DEFAULT_LOG_BUFFER_SIZE))


def _find_caller():
    """The module name and a hashable key of the first call site outside this file."""
    frame = sys._getframe(2)
    while frame:
        code = frame.f_code
        if os.path.join("utils", "logger.") not in code.co_filename:
            mod_name = frame.f_globals["__name__"]
            if mod_name == "__main__":
                mod_name = "detectron2"
            return mod_name, (code.co_filename, frame.f_lineno, code.co_name)
        frame = frame.f_back


_LOG_COUNTER = Counter()
_LOG_TIMER = {}


def log_first_n(lvl, msg, n=1, *, name=None, key="caller"):
    """
    Logs only the first n times. `key` ("caller", "message" or a tuple of both) says what
    makes a log a repetition: the call site, the message, or both.
    """
    if isinstance(key, str):
        key = (key,)
    assert len(key) > 0

    caller_module, caller_key = _find_caller()
    hash_key = (caller_key if "caller" in key else ()) + ((msg,) if "message" in key else ())

    _LOG_COUNTER[hash_key] += 1
    if _LOG_COUNTER[hash_key] <= n:
        logging.getLogger(name or caller_module).log(lvl, msg)


def log_every_n(lvl, msg, n=1, *, name=None):
    """Logs the 1st, (n+1)th, (2n+1)th ... call of a call site."""
    caller_module, key = _find_caller()
    _LOG_COUNTER[key] += 1
    if n == 1 or _LOG_COUNTER[key] % n == 1:
        logging.getLogger(name or caller_module).log(lvl, msg)


def log_every_n_seconds(lvl, msg, n=1, *, name=None):
    """Logs at most once per n seconds for a call site."""
    caller_module, key = _find_caller()
    now = time.time()
    if key not in _LOG_TIMER or now - _LOG_TIMER[key] >= n:
        logging.getLogger(name or caller_module).log(lvl, msg)
        _LOG_TIMER[key] = now


def create_small_table(small_dict):
    """One-row pipe table with the dict's keys as headers."""
    keys, values = tuple(zip(*small_dict.items()))
    return tabulate(
        [values],
        headers=keys,
        tablefmt="pipe",
        floatfmt=".3f",
        stralign="center",
        numalign="center",
    )


def _log_api_usage(identifier: str):
    torch._C._log_api_usage_once("detectron2." + identifier)
