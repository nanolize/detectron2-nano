# Copyright (c) Facebook, Inc. and its affiliates.
import contextlib
import copy
import itertools
import logging
import numpy as np
import pickle
import random
from typing import Callable, Union
import torch
import torch.utils.data as data
from torch.utils.data.sampler import Sampler

from detectron2.utils.serialize import PicklableWrapper

__all__ = ["MapDataset", "DatasetFromList", "AspectRatioGroupedDataset", "ToIterableDataset"]

logger = logging.getLogger(__name__)


def _roundrobin(*iterables):
    pending = [iter(it).__next__ for it in iterables]
    while pending:
        try:
            for i, take in enumerate(pending):
                yield take()
        except StopIteration:
            # Go on with the iterator after the exhausted one.
            pending = pending[i + 1 :] + pending[:i]


def _shard_iterator_dataloader_worker(iterable, chunk_size=1):
    """Inside a dataloader worker, yields only this worker's share of `iterable`: the
    workers take turns at chunks of chunk_size consecutive elements."""
    info = data.get_worker_info()
    if info is None or info.num_workers == 1:
        yield from iterable
    else:
        # Each slice gets its own iterator, so `iterable` must restart the same on every iter().
        yield from _roundrobin(
            *[
                itertools.islice(
                    iterable, info.id * chunk_size + i, None, info.num_workers * chunk_size
                )
                for i in range(chunk_size)
            ]
        )


class _MapIterableDataset(data.IterableDataset):
    def __init__(self, dataset, map_func):
        self._dataset = dataset
        self._map_func = PicklableWrapper(map_func)

    def __len__(self):
        return len(self._dataset)

    def __iter__(self):
        for x in map(self._map_func, self._dataset):
            if x is not None:
                yield x


class MapDataset(data.Dataset):
    """Applies map_func to a dataset's elements. Where it returns None, a map-style dataset
    retries with another random index and an iterable one skips the element."""

    def __init__(self, dataset, map_func):
        self._dataset = dataset
        self._map_func = PicklableWrapper(map_func)
        self._rng = random.Random(42)
        self._fallback_candidates = set(range(len(dataset)))

    def __new__(cls, dataset, map_func):
        if isinstance(dataset, data.IterableDataset):
            return _MapIterableDataset(dataset, map_func)
        return super().__new__(cls)

    def __getnewargs__(self):
        return self._dataset, self._map_func

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, idx):
        cur_idx = int(idx)
        for retry_count in itertools.count(1):
            mapped = self._map_func(self._dataset[cur_idx])
            if mapped is not None:
                self._fallback_candidates.add(cur_idx)
                return mapped
            self._fallback_candidates.discard(cur_idx)
            cur_idx = self._rng.sample(list(self._fallback_candidates), k=1)[0]
            if retry_count >= 3:
                logger.warning(
                    "Failed to apply `_map_func` for idx: {}, retry count: {}".format(
                        idx, retry_count
                    )
                )


class _TorchSerializedList:
    """Holds a list as one byte tensor of pickles, so that dataloader workers share it
    instead of copying it through refcount writes."""

    def __init__(self, lst: list):
        logger.info(
            "Serializing {} elements to byte tensors and concatenating them all ...".format(
                len(lst)
            )
        )
        blobs = [np.frombuffer(pickle.dumps(x, protocol=-1), dtype=np.uint8) for x in lst]
        # _addr[i] is the end offset of element i in _lst.
        self._addr = torch.from_numpy(
            np.cumsum(np.asarray([len(x) for x in blobs], dtype=np.int64))
        )
        self._lst = torch.from_numpy(np.concatenate(blobs))
        logger.info("Serialized dataset takes {:.2f} MiB".format(len(self._lst) / 1024**2))

    def __len__(self):
        return len(self._addr)

    def __getitem__(self, idx):
        start = 0 if idx == 0 else self._addr[idx - 1].item()
        return pickle.loads(memoryview(self._lst[start : self._addr[idx].item()].numpy()))


_DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD = _TorchSerializedList


@contextlib.contextmanager
def set_default_dataset_from_list_serialize_method(new):
    global _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD
    orig = _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD
    _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD = new
    yield
    _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD = orig


class DatasetFromList(data.Dataset):
    def __init__(
        self,
        lst: list,
        copy: bool = True,
        serialize: Union[bool, Callable] = True,
    ):
        """copy: deep-copy each element handed out (not needed, and not done, when serializing).
        serialize: True for the default method, or a callable that turns the list into the
        indexable store."""
        self._lst = lst
        self._copy = copy
        if not isinstance(serialize, (bool, Callable)):
            raise TypeError(f"Unsupported type for argument `serailzie`: {serialize}")
        self._serialize = serialize is not False
        if self._serialize:
            method = (
                serialize
                if isinstance(serialize, Callable)
                else _DEFAULT_DATASET_FROM_LIST_SERIALIZE_METHOD
            )
            logger.info(f"Serializing the dataset using: {method}")
            self._lst = method(self._lst)

    def __len__(self):
        return len(self._lst)

    def __getitem__(self, idx):
        item = self._lst[idx]
        return copy.deepcopy(item) if self._copy and not self._serialize else item


class ToIterableDataset(data.IterableDataset):
    def __init__(
        self,
        dataset: data.Dataset,
        sampler: Sampler,
        shard_sampler: bool = True,
        shard_chunk_size: int = 1,
    ):
        """shard_sampler: split the sampler's indices among the dataloader workers; turn it
        off only for a sampler that already shards by worker."""
        assert not isinstance(dataset, data.IterableDataset), dataset
        assert isinstance(sampler, Sampler), sampler
        self.dataset = dataset
        self.sampler = sampler
        self.shard_sampler = shard_sampler
        self.shard_chunk_size = shard_chunk_size

    def __iter__(self):
        sampler = self.sampler
        if self.shard_sampler:
            sampler = _shard_iterator_dataloader_worker(sampler, self.shard_chunk_size)
        for idx in sampler:
            yield self.dataset[idx]

    def __len__(self):
        return len(self.sampler)


class AspectRatioGroupedDataset(data.IterableDataset):
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size
        # Landscape (w > h) and portrait elements wait in separate buckets.
        self._buckets = [[], []]

    def __iter__(self):
        for d in self.dataset:
            bucket = self._buckets[0 if d["width"] > d["height"] else 1]
            bucket.append(d)
            if len(bucket) == self.batch_size:
                batch = bucket[:]
                bucket.clear()
                yield batch
