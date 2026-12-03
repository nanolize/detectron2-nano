# Copyright (c) Facebook, Inc. and its affiliates.
import numpy as np
from torch.utils.data.sampler import BatchSampler, Sampler


class GroupedBatchSampler(BatchSampler):
    def __init__(self, sampler, group_ids, batch_size):
        """group_ids[i] is the group of dataset index i; a batch only holds one group."""
        if not isinstance(sampler, Sampler):
            raise ValueError(
                "sampler should be an instance of "
                "torch.utils.data.Sampler, but got sampler={}".format(sampler)
            )
        self.sampler = sampler
        self.group_ids = np.asarray(group_ids)
        assert self.group_ids.ndim == 1
        self.batch_size = batch_size
        self.buffer_per_group = {k: [] for k in np.unique(self.group_ids).tolist()}

    def __iter__(self):
        for idx in self.sampler:
            pending = self.buffer_per_group[self.group_ids[idx]]
            pending.append(idx)
            if len(pending) == self.batch_size:
                yield pending[:]
                pending.clear()

    def __len__(self):
        raise NotImplementedError("len() of GroupedBatchSampler is not well-defined.")
