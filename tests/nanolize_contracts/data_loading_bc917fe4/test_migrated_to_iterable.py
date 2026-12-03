import itertools
import operator

from torch.utils import data

from detectron2.data.build import build_batch_data_loader
from detectron2.data.common import DatasetFromList, ToIterableDataset
from detectron2.data.samplers import TrainingSampler


def test_to_iterable():
    sampler = TrainingSampler(100, seed=10)
    gt_output = list(itertools.islice(sampler, 100))
    assert set(gt_output) == set(range(100))

    dataset = DatasetFromList(list(range(100)))
    dataset = ToIterableDataset(dataset, sampler)
    data_loader = data.DataLoader(dataset, num_workers=0, collate_fn=operator.itemgetter(0))

    output = list(itertools.islice(data_loader, 100))
    assert output == gt_output

    # The original builds this loader by hand with the project's worker seed
    # reset as worker_init_fn; build_batch_data_loader is the public way to get
    # a two-worker loader over the same iterable dataset with that reset.
    data_loader = build_batch_data_loader(
        dataset,
        None,
        1,
        num_workers=2,
        collate_fn=operator.itemgetter(0),
    )
    output = list(itertools.islice(data_loader, 100))
    # multiple workers should not lead to duplicate or different data
    assert output == gt_output
