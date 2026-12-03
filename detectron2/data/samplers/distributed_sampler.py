# Copyright (c) Facebook, Inc. and its affiliates.
import itertools
import logging
import math
from collections import Counter
from typing import Optional
import torch
from torch.utils.data.sampler import Sampler

from detectron2.utils import comm

logger = logging.getLogger(__name__)


def _init_stream(sampler, shuffle, seed):
    sampler._shuffle = shuffle
    sampler._seed = int(comm.shared_random_seed() if seed is None else seed)
    sampler._rank = comm.get_rank()
    sampler._world_size = comm.get_world_size()


def _local_share(sampler):
    """The endless index stream is the same in every worker (shared seed); each worker
    takes every world_size-th element of it, starting at its rank."""
    yield from itertools.islice(
        sampler._infinite_indices(), sampler._rank, None, sampler._world_size
    )


def _epochs(sampler):
    g = torch.Generator()
    g.manual_seed(sampler._seed)
    while True:
        indices = sampler._get_epoch_indices(g)
        if sampler._shuffle:
            indices = indices[torch.randperm(len(indices), generator=g)]
        yield from indices.tolist()


class TrainingSampler(Sampler):
    def __init__(self, size: int, shuffle: bool = True, seed: Optional[int] = None):
        if not isinstance(size, int):
            raise TypeError(f"TrainingSampler(size=) expects an int. Got type {type(size)}.")
        if size <= 0:
            raise ValueError(f"TrainingSampler(size=) expects a positive int. Got {size}.")
        self._size = size
        _init_stream(self, shuffle, seed)

    def __iter__(self):
        return _local_share(self)

    def _infinite_indices(self):
        return _epochs(self)

    def _get_epoch_indices(self, generator):
        return torch.arange(self._size)


class RandomSubsetTrainingSampler(TrainingSampler):
    def __init__(
        self,
        size: int,
        subset_ratio: float,
        shuffle: bool = True,
        seed_shuffle: Optional[int] = None,
        seed_subset: Optional[int] = None,
    ):
        super().__init__(size=size, shuffle=shuffle, seed=seed_shuffle)
        assert 0.0 < subset_ratio <= 1.0
        self._size_subset = int(size * subset_ratio)
        assert self._size_subset > 0
        self._seed_subset = int(comm.shared_random_seed() if seed_subset is None else seed_subset)

        g = torch.Generator()
        g.manual_seed(self._seed_subset)
        self._indexes_subset = torch.randperm(self._size, generator=g)[: self._size_subset]

        logger.info("Using RandomSubsetTrainingSampler......")
        logger.info(f"Randomly sample {self._size_subset} data from the original {self._size} data")

    def _get_epoch_indices(self, generator):
        return self._indexes_subset


class RepeatFactorTrainingSampler(Sampler):
    def __init__(self, repeat_factors, *, shuffle=True, seed=None):
        """repeat_factors is a float tensor with one entry per dataset index: its integer
        part is how often an epoch repeats the index, its fraction the chance of once more."""
        _init_stream(self, shuffle, seed)
        self._int_part = torch.trunc(repeat_factors)
        self._frac_part = repeat_factors - self._int_part

    @staticmethod
    def repeat_factors_from_category_frequency(dataset_dicts, repeat_thresh, sqrt=True):
        """An image's factor is the largest max(1, f(repeat_thresh / freq)) over its categories,
        freq being the share of images that hold the category and f the square root or identity."""
        per_image = [{ann["category_id"] for ann in d["annotations"]} for d in dataset_dicts]
        freq = {
            cat: n / len(dataset_dicts)
            for cat, n in Counter(itertools.chain.from_iterable(per_image)).items()
        }
        rep = {
            cat: max(1.0, math.sqrt(repeat_thresh / f) if sqrt else repeat_thresh / f)
            for cat, f in freq.items()
        }
        for cat in sorted(rep):
            logger.info(f"Cat ID {cat}: freq={freq[cat]:.2f}, rep={rep[cat]:.2f}")
        return torch.tensor(
            [max((rep[cat] for cat in cats), default=1.0) for cats in per_image],
            dtype=torch.float32,
        )

    def __iter__(self):
        return _local_share(self)

    def _infinite_indices(self):
        return _epochs(self)

    def _get_epoch_indices(self, generator):
        rands = torch.rand(len(self._frac_part), generator=generator)
        repeats = self._int_part + (rands < self._frac_part).float()
        return torch.repeat_interleave(torch.arange(len(repeats)), repeats.long())


class InferenceSampler(Sampler):
    def __init__(self, size: int):
        self._size = size
        assert size > 0
        self._rank = comm.get_rank()
        self._world_size = comm.get_world_size()
        self._local_indices = self._get_local_indices(size, self._world_size, self._rank)

    @staticmethod
    def _get_local_indices(total_size, world_size, rank):
        # Contiguous shards; the first total_size % world_size ranks hold one more.
        shard, extra = divmod(total_size, world_size)
        begin = shard * rank + min(rank, extra)
        return range(begin, min(begin + shard + (rank < extra), total_size))

    def __iter__(self):
        yield from self._local_indices

    def __len__(self):
        return len(self._local_indices)
