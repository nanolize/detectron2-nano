import datetime
import json
import logging
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from functools import cached_property
from typing import Optional

import torch
from fvcore.common.history_buffer import HistoryBuffer

from detectron2.utils.file_io import PathManager

__all__ = [
    "get_event_storage",
    "has_event_storage",
    "JSONWriter",
    "TensorboardXWriter",
    "CommonMetricPrinter",
    "EventStorage",
]

_CURRENT_STORAGE_STACK = []


def get_event_storage():
    assert (
        _CURRENT_STORAGE_STACK
    ), "get_event_storage() has to be called inside a 'with EventStorage(...)' context!"
    return _CURRENT_STORAGE_STACK[-1]


def has_event_storage():
    return len(_CURRENT_STORAGE_STACK) > 0


class EventWriter:
    def write(self):
        raise NotImplementedError

    def close(self):
        pass


class JSONWriter(EventWriter):
    """Appends the scalars not written yet to a file, one json object per iteration and line."""

    def __init__(self, json_file, window_size=20):
        self._file_handle = PathManager.open(json_file, "a")
        self._window_size = window_size
        self._last_write = -1

    def write(self):
        storage = get_event_storage()
        to_save = defaultdict(dict)
        for k, (v, itr) in storage.latest_with_smoothing_hint(self._window_size).items():
            if itr > self._last_write:
                to_save[itr][k] = v
        if to_save:
            self._last_write = max(to_save)

        for itr, scalars in to_save.items():
            scalars["iteration"] = itr
            self._file_handle.write(json.dumps(scalars, sort_keys=True) + "\n")
        self._file_handle.flush()
        try:
            os.fsync(self._file_handle.fileno())
        except AttributeError:
            pass

    def close(self):
        self._file_handle.close()


class TensorboardXWriter(EventWriter):
    def __init__(self, log_dir: str, window_size: int = 20, **kwargs):
        """kwargs go to torch.utils.tensorboard.SummaryWriter, which is created on first use."""
        self._window_size = window_size
        self._writer_args = {"log_dir": log_dir, **kwargs}
        self._last_write = -1

    @cached_property
    def _writer(self):
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(**self._writer_args)

    def write(self):
        storage = get_event_storage()
        last_write = self._last_write
        for k, (v, itr) in storage.latest_with_smoothing_hint(self._window_size).items():
            if itr > self._last_write:
                self._writer.add_scalar(k, v, itr)
                last_write = max(last_write, itr)
        self._last_write = last_write

        # the storage keeps images and histograms until this, their only consumer, clears them
        if storage._vis_data:
            for img_name, img, step_num in storage._vis_data:
                self._writer.add_image(img_name, img, step_num)
            storage.clear_images()
        if storage._histograms:
            for params in storage._histograms:
                self._writer.add_histogram_raw(**params)
            storage.clear_histograms()

    def close(self):
        if "_writer" in self.__dict__:
            self._writer.close()


class CommonMetricPrinter(EventWriter):

    def __init__(self, max_iter: Optional[int] = None, window_size: int = 20):
        """Without max_iter no ETA is printed."""
        self.logger = logging.getLogger("detectron2.utils.events")
        self._max_iter = max_iter
        self._window_size = window_size
        self._last_write = None  # (iteration, time) of the last write(), for the fallback ETA

    def _get_eta(self, storage) -> Optional[str]:
        if self._max_iter is None:
            return ""
        iteration = storage.iter
        remaining = self._max_iter - iteration - 1
        try:
            eta_seconds = storage.history("time").median(1000) * remaining
            storage.put_scalar("eta_seconds", eta_seconds, smoothing_hint=False)
            return str(datetime.timedelta(seconds=int(eta_seconds)))
        except KeyError:
            # no "time" scalar: estimate from the wall time between two calls
            eta_string = None
            now = time.perf_counter()
            if self._last_write is not None:
                last_iter, last_time = self._last_write
                eta_seconds = (now - last_time) / (iteration - last_iter) * remaining
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
            self._last_write = (iteration, now)
            return eta_string

    def write(self):
        storage = get_event_storage()
        iteration = storage.iter
        if iteration == self._max_iter:
            return

        def timing(name, average):
            try:
                history = storage.history(name)
            except KeyError:
                return ""
            return "{0}: {1:.4f}  last_{0}: {2:.4f}  ".format(
                name, average(history), history.latest()
            )

        def medians(tag):
            return "  ".join(
                "{}: {:.4g}".format(k, v.median(storage.count_samples(k, self._window_size)))
                for k, v in storage.histories().items()
                if tag in k
            )

        data_time = timing(
            "data_time", lambda h: h.avg(storage.count_samples("data_time", self._window_size))
        )
        iter_time = timing("time", lambda h: h.global_avg())
        try:
            lr = "{:.5g}".format(storage.history("lr").latest())
        except KeyError:
            lr = "N/A"
        eta = self._get_eta(storage)
        memory = ""
        if torch.cuda.is_available():
            memory = "max_mem: {:.0f}M".format(torch.cuda.max_memory_allocated() / 1024.0 / 1024.0)

        # dev/parse_results.sh greps this line for max_mem
        self.logger.info(
            " {}iter: {}  {}  {}  {}{} lr: {}  {}".format(
                f"eta: {eta}  " if eta else "",
                iteration,
                medians("loss"),
                medians("[metric]"),
                iter_time,
                data_time,
                lr,
                memory,
            )
        )


class EventStorage:
    def __init__(self, start_iter=0):
        self._history = defaultdict(HistoryBuffer)
        self._smoothing_hints = {}
        self._latest_scalars = {}
        self._iter = start_iter
        self._current_prefix = ""
        self._vis_data = []
        self._histograms = []

    def put_image(self, img_name, img_tensor):
        """img_tensor: RGB, (3, H, W), uint8 in [0, 255] or float in [0, 1]."""
        self._vis_data.append((img_name, img_tensor, self._iter))

    def put_scalar(self, name, value, smoothing_hint=True, cur_iter=None):
        """smoothing_hint: whether writers should smooth the scalar; fixed per name."""
        name = self._current_prefix + name
        if cur_iter is None:
            cur_iter = self._iter
        value = float(value)
        self._history[name].update(value, cur_iter)
        self._latest_scalars[name] = (value, cur_iter)

        existing_hint = self._smoothing_hints.get(name)
        if existing_hint is not None:
            assert (
                existing_hint == smoothing_hint
            ), "Scalar {} was put with a different smoothing_hint!".format(name)
        else:
            self._smoothing_hints[name] = smoothing_hint

    def put_scalars(self, *, smoothing_hint=True, cur_iter=None, **kwargs):
        for k, v in kwargs.items():
            self.put_scalar(k, v, smoothing_hint=smoothing_hint, cur_iter=cur_iter)

    def put_histogram(self, hist_name, hist_tensor, bins=1000):
        ht_min, ht_max = hist_tensor.min().item(), hist_tensor.max().item()
        edges = torch.linspace(start=ht_min, end=ht_max, steps=bins + 1, dtype=torch.float32)
        # the keyword arguments of SummaryWriter.add_histogram_raw
        self._histograms.append(
            dict(
                tag=hist_name,
                min=ht_min,
                max=ht_max,
                num=len(hist_tensor),
                sum=float(hist_tensor.sum()),
                sum_squares=float(torch.sum(hist_tensor**2)),
                bucket_limits=edges[1:].tolist(),
                bucket_counts=torch.histc(hist_tensor, bins=bins).tolist(),
                global_step=self._iter,
            )
        )

    def history(self, name):
        ret = self._history.get(name)
        if ret is None:
            raise KeyError("No history metric available for {}!".format(name))
        return ret

    def histories(self):
        return self._history

    def latest(self):
        """name -> (latest value, iteration it was put at)"""
        return self._latest_scalars

    def latest_with_smoothing_hint(self, window_size=20):
        """Like latest(), with the window median where the smoothing hint is set."""
        return {
            k: (
                self._history[k].median(self.count_samples(k, window_size))
                if self._smoothing_hints[k]
                else v,
                itr,
            )
            for k, (v, itr) in self._latest_scalars.items()
        }

    def count_samples(self, name, window_size=20):
        """Number of samples put in the last window_size iterations."""
        data = self._history[name].values()
        samples = 0
        for _, itr in reversed(data):
            if itr <= data[-1][1] - window_size:
                break
            samples += 1
        return samples

    def smoothing_hints(self):
        return self._smoothing_hints

    def step(self):
        self._iter += 1

    @property
    def iter(self):
        return self._iter

    @iter.setter
    def iter(self, val):
        self._iter = int(val)

    @property
    def iteration(self):
        return self._iter

    def __enter__(self):
        _CURRENT_STORAGE_STACK.append(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        assert _CURRENT_STORAGE_STACK[-1] == self
        _CURRENT_STORAGE_STACK.pop()

    @contextmanager
    def name_scope(self, name):
        old_prefix = self._current_prefix
        self._current_prefix = name.rstrip("/") + "/"
        yield
        self._current_prefix = old_prefix

    def clear_images(self):
        self._vis_data = []

    def clear_histograms(self):
        self._histograms = []
