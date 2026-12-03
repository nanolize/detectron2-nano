# Copyright (c) Facebook, Inc. and its affiliates.
import random
from collections import deque
from typing import Any, Collection, Iterable, Iterator, List, Sequence

Loader = Iterable[Any]


class CombinedDataLoader:
    """Infinite stream of batches drawn from several loaders with the given sampling ratios."""

    BATCH_COUNT = 100

    def __init__(self, loaders: Collection[Loader], batch_size: int, ratios: Sequence[float]):
        self.loaders = loaders
        self.batch_size = batch_size
        self.ratios = ratios

    def __iter__(self) -> Iterator[List[Any]]:
        iters = [iter(loader) for loader in self.loaders]
        indices = []
        # One pool for all loaders: what is left of a loader's batch also fills other loaders' slots.
        pool = deque()
        while True:
            if not indices:
                indices = random.choices(
                    range(len(iters)), self.ratios, k=self.batch_size * self.BATCH_COUNT
                )
            batch = []
            try:
                for i in indices[: self.batch_size]:
                    if not pool:
                        pool.extend(next(iters[i]))
                    batch.append(pool.popleft())
            except StopIteration:
                return
            indices = indices[self.batch_size :]
            yield batch
