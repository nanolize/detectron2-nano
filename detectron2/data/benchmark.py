# Copyright (c) Facebook, Inc. and its affiliates.
import logging
import numpy as np
from typing import List, Tuple
import torch
import tqdm
from fvcore.common.timer import Timer

from detectron2.utils import comm

from .build import build_batch_data_loader
from .common import DatasetFromList, MapDataset
from .samplers import TrainingSampler

logger = logging.getLogger(__name__)


class _EmptyMapDataset(torch.utils.data.Dataset):
    """Loads every item of the dataset and returns a tiny placeholder for it."""

    def __init__(self, dataset):
        self.ds = dataset

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        _ = self.ds[idx]
        return [0]


def iter_benchmark(
    iterator, num_iter: int, warmup: int = 5, max_time_seconds: float = 60
) -> Tuple[float, List[float]]:
    """
    Times `num_iter` iterations after `warmup` untimed ones, stopping early once
    `max_time_seconds` are spent.

    Returns:
        float: average seconds per iteration.
        list[float]: seconds of each iteration.
    """
    num_iter, warmup = int(num_iter), int(warmup)

    iterator = iter(iterator)
    for _ in range(warmup):
        next(iterator)
    timer = Timer()
    all_times = []
    for curr_iter in tqdm.trange(num_iter):
        start = timer.seconds()
        if start > max_time_seconds:
            num_iter = curr_iter
            break
        next(iterator)
        all_times.append(timer.seconds() - start)
    return timer.seconds() / num_iter, all_times


class DataLoaderBenchmark:
    def __init__(
        self,
        dataset,
        *,
        mapper,
        sampler=None,
        total_batch_size,
        num_workers=0,
        max_time_seconds: int = 90,
    ):
        """
        `max_time_seconds` bounds each benchmark; the other arguments are those of
        build_detection_train_loader.
        """
        if isinstance(dataset, list):
            dataset = DatasetFromList(dataset, copy=False, serialize=True)
        if sampler is None:
            sampler = TrainingSampler(len(dataset))

        self.dataset = dataset
        self.mapper = mapper
        self.sampler = sampler
        self.total_batch_size = total_batch_size
        self.num_workers = num_workers
        self.per_gpu_batch_size = self.total_batch_size // comm.get_world_size()
        self.max_time_seconds = max_time_seconds

    def _benchmark(self, iterator, num_iter, warmup, msg=None):
        avg, all_times = iter_benchmark(iterator, num_iter, warmup, self.max_time_seconds)
        if msg is not None:
            self._log_time(msg, avg, all_times)
        return avg, all_times

    def _log_time(self, msg, avg, all_times, distributed=False):
        percentiles = [np.percentile(all_times, k, interpolation="nearest") for k in [1, 5, 95, 99]]
        if distributed:
            avgs = comm.all_gather(avg)
            percentiles_per_gpu = comm.all_gather(percentiles)
            if comm.get_rank() > 0:
                return
            names = [f"GPU{idx} {msg}" for idx in range(len(avgs))]
        else:
            avgs, percentiles_per_gpu, names = [avg], [percentiles], [msg]
        for name, avg, p in zip(names, avgs, percentiles_per_gpu):
            logger.info(
                f"{name}: avg={1.0/avg:.1f} it/s, "
                f"p1={p[0]:.2g}s, p5={p[1]:.2g}s, "
                f"p95={p[2]:.2g}s, p99={p[3]:.2g}s."
            )

    def _sample_forever(self, func):
        while True:
            for k in self.sampler:
                yield func(self.dataset[k])

    def _loader(self, num_workers, dataset=None):
        if dataset is None:
            dataset = MapDataset(self.dataset, self.mapper)
        return build_batch_data_loader(
            dataset, self.sampler, self.total_batch_size, num_workers=num_workers
        )

    def benchmark_dataset(self, num_iter, warmup=5):
        self._benchmark(self._sample_forever(lambda x: x), num_iter, warmup, "Dataset Alone")

    def benchmark_mapper(self, num_iter, warmup=5):
        self._benchmark(
            self._sample_forever(self.mapper),
            num_iter,
            warmup,
            "Single Process Mapper (sec/sample)",
        )

    def benchmark_workers(self, num_iter, warmup=10):
        candidates = [0, 1]
        if self.num_workers not in candidates:
            candidates.append(self.num_workers)

        dataset = MapDataset(self.dataset, self.mapper)
        for n in candidates:
            loader = self._loader(n, dataset)
            self._benchmark(
                iter(loader),
                num_iter * max(n, 1),
                warmup * max(n, 1),
                f"DataLoader ({n} workers, bs={self.per_gpu_batch_size})",
            )
            del loader

    def benchmark_IPC(self, num_iter, warmup=10):
        """Times the data loader with workers that send nothing back: the rest is IPC overhead."""
        n = self.num_workers
        loader = self._loader(n, _EmptyMapDataset(MapDataset(self.dataset, self.mapper)))
        self._benchmark(
            iter(loader),
            num_iter * max(n, 1),
            warmup * max(n, 1),
            f"DataLoader ({n} workers, bs={self.per_gpu_batch_size}) w/o comm",
        )

    def benchmark_distributed(self, num_iter, warmup=10):
        gpu = comm.get_world_size()
        n = self.num_workers
        loader = self._loader(n)

        timer = Timer()
        loader = iter(loader)
        next(loader)
        startup_time = timer.seconds()
        logger.info("Dataloader startup time: {:.2f} seconds".format(startup_time))

        comm.synchronize()

        avg, all_times = self._benchmark(loader, num_iter * max(n, 1), warmup * max(n, 1))
        del loader
        self._log_time(
            f"DataLoader ({gpu} GPUs x {n} workers, total bs={self.total_batch_size})",
            avg,
            all_times,
            True,
        )
