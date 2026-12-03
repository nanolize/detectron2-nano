import pickle

import pytest
import torch
from torch.utils import data as torchdata

from detectron2.data import DatasetFromList, MapDataset, ToIterableDataset
from detectron2.data import common
from detectron2.data.common import AspectRatioGroupedDataset
from detectron2.data.samplers import InferenceSampler


def double_unless_two(x):
    if x == 2:
        return None
    return x * 2


class Counting(torchdata.IterableDataset):
    def __init__(self, values):
        self.values = values

    def __iter__(self):
        yield from self.values

    def __len__(self):
        return len(self.values)


# ------------------------------------------------------------ DatasetFromList


def test_dataset_from_list_default_serializes_and_returns_fresh_copies():
    source = [{"a": [1, 2]}, {"a": [3]}, {"b": "x"}]
    ds = DatasetFromList(source)
    assert isinstance(ds, torchdata.Dataset)
    assert len(ds) == 3
    assert [ds[i] for i in range(3)] == [{"a": [1, 2]}, {"a": [3]}, {"b": "x"}]
    item = ds[0]
    item["a"].append(99)
    assert ds[0] == {"a": [1, 2]}
    assert source[0] == {"a": [1, 2]}
    # a change of the source after construction does not reach the dataset
    source[1]["a"].append(4)
    assert ds[1] == {"a": [3]}


def test_dataset_from_list_copy_without_serialize():
    source = [{"a": [1, 2]}, {"a": [3]}]
    ds = DatasetFromList(source, copy=True, serialize=False)
    assert len(ds) == 2
    item = ds[0]
    assert item == {"a": [1, 2]}
    item["a"].append(99)
    assert source[0] == {"a": [1, 2]}
    assert ds[0] == {"a": [1, 2]}


def test_dataset_from_list_no_copy_without_serialize_shares_elements():
    source = [{"a": [1, 2]}, {"a": [3]}]
    ds = DatasetFromList(source, copy=False, serialize=False)
    item = ds[1]
    item["a"].append(99)
    assert source[1] == {"a": [3, 99]}
    assert ds[1] == {"a": [3, 99]}


def test_dataset_from_list_empty_without_serialize():
    ds = DatasetFromList([], serialize=False)
    assert len(ds) == 0
    with pytest.raises(IndexError):
        ds[0]


def test_dataset_from_list_single_element_and_last_index():
    ds = DatasetFromList(["only"])
    assert len(ds) == 1
    assert ds[0] == "only"
    ds = DatasetFromList(list(range(5)))
    assert ds[4] == 4
    assert ds[0] == 0


def test_dataset_from_list_custom_serialize_method():
    ds = DatasetFromList([1, 2, 3], serialize=torch.tensor)
    assert len(ds) == 3
    assert ds[2] == torch.tensor(3)
    assert isinstance(ds[2], torch.Tensor)

    calls = []

    def keep_reversed(lst):
        calls.append(list(lst))
        return list(reversed(lst))

    ds = DatasetFromList([1, 2, 3], serialize=keep_reversed)
    assert calls == [[1, 2, 3]]
    assert [ds[i] for i in range(3)] == [3, 2, 1]


def test_dataset_from_list_rejects_other_serialize_values():
    with pytest.raises(TypeError, match="Unsupported type for argument"):
        DatasetFromList([1, 2, 3], serialize=3)
    with pytest.raises(TypeError, match="Unsupported type for argument"):
        DatasetFromList([1, 2, 3], serialize=None)


def test_dataset_from_list_is_the_same_class_in_both_modules():
    ds = common.DatasetFromList([5, 6])
    assert isinstance(ds, DatasetFromList)
    assert [ds[0], ds[1]] == [5, 6]


# ----------------------------------------------------------------- MapDataset


def test_map_dataset_map_style():
    ds = MapDataset(DatasetFromList([1, 2, 3]), double_unless_two)
    assert isinstance(ds, MapDataset)
    assert isinstance(ds, torchdata.Dataset)
    assert not isinstance(ds, torchdata.IterableDataset)
    assert len(ds) == 3
    assert ds[0] == 2
    assert ds[2] == 6
    # the element that maps to None is replaced by another one
    for _ in range(10):
        assert ds[1] in [2, 6]
    # the other elements are still served as before
    assert ds[0] == 2
    assert ds[2] == 6


def test_map_dataset_accepts_integer_like_index():
    ds = MapDataset(DatasetFromList([10, 20, 30]), lambda x: x + 1)
    assert ds[torch.tensor(2)] == 31
    assert ds[1] == 21


def test_map_dataset_fallback_avoids_elements_that_failed_before():
    def only_last(x):
        return x if x == 4 else None

    ds = MapDataset(DatasetFromList([0, 1, 2, 3, 4]), only_last)
    assert [ds[i] for i in range(5)] == [4, 4, 4, 4, 4]
    assert [ds[i] for i in range(5)] == [4, 4, 4, 4, 4]


def test_map_dataset_over_plain_list():
    ds = MapDataset([3, 4], str)
    assert len(ds) == 2
    assert [ds[0], ds[1]] == ["3", "4"]


def test_map_dataset_iterable_style_skips_none():
    ds = MapDataset(Counting([1, 2, 3, 2, 5]), double_unless_two)
    assert isinstance(ds, torchdata.IterableDataset)
    assert list(iter(ds)) == [2, 6, 10]
    # a second pass gives the same
    assert list(ds) == [2, 6, 10]
    # the length is that of the wrapped dataset, skipped elements included
    assert len(ds) == 5


def test_map_dataset_iterable_style_empty():
    ds = MapDataset(Counting([]), double_unless_two)
    assert list(ds) == []
    assert len(ds) == 0


def test_map_dataset_pickles_with_a_lambda():
    ds = MapDataset(DatasetFromList([1, 2, 3]), lambda x: x * 2)
    restored = pickle.loads(pickle.dumps(ds))
    assert isinstance(restored, MapDataset)
    assert len(restored) == 3
    assert [restored[i] for i in range(3)] == [2, 4, 6]
    # the original still works after it was pickled
    assert ds[1] == 4


def test_map_dataset_getnewargs_rebuild_the_dataset():
    inner = DatasetFromList([1, 2, 3])
    ds = MapDataset(inner, lambda x: x + 100)
    args = ds.__getnewargs__()
    assert isinstance(args, tuple)
    assert len(args) == 2
    assert len(args[0]) == 3
    assert [args[0][i] for i in range(3)] == [1, 2, 3]
    assert args[1](5) == 105
    rebuilt = MapDataset(*args)
    assert isinstance(rebuilt, MapDataset)
    assert [rebuilt[i] for i in range(3)] == [101, 102, 103]


def test_map_dataset_common_module_name():
    ds = common.MapDataset(DatasetFromList([1, 2, 3]), double_unless_two)
    assert isinstance(ds, MapDataset)
    assert ds[2] == 6


# ---------------------------------------------------------- ToIterableDataset


def test_to_iterable_dataset_follows_sampler_order():
    ds = DatasetFromList(["a", "b", "c", "d"])
    sampler = torchdata.SequentialSampler(range(4))
    it = ToIterableDataset(ds, sampler)
    assert isinstance(it, torchdata.IterableDataset)
    assert len(it) == 4
    assert list(it) == ["a", "b", "c", "d"]
    # iterating again starts over
    assert list(it) == ["a", "b", "c", "d"]


def test_to_iterable_dataset_sampler_decides_what_is_yielded():
    ds = DatasetFromList([10, 11, 12, 13, 14])
    sampler = torchdata.SubsetRandomSampler([3])
    it = ToIterableDataset(ds, sampler)
    assert len(it) == 1
    assert list(it) == [13]

    it = ToIterableDataset(ds, InferenceSampler(len(ds)), shard_sampler=False)
    assert len(it) == 5
    assert list(it) == [10, 11, 12, 13, 14]

    it = ToIterableDataset(ds, InferenceSampler(len(ds)), shard_sampler=True, shard_chunk_size=2)
    assert list(it) == [10, 11, 12, 13, 14]


def test_to_iterable_dataset_empty():
    it = ToIterableDataset(DatasetFromList([], serialize=False), torchdata.SequentialSampler([]))
    assert len(it) == 0
    assert list(it) == []


def test_to_iterable_dataset_rejects_iterable_dataset_and_non_sampler():
    ds = DatasetFromList([1, 2, 3])
    with pytest.raises(AssertionError):
        ToIterableDataset(Counting([1, 2]), torchdata.SequentialSampler(range(2)))
    with pytest.raises(AssertionError):
        ToIterableDataset(ds, [0, 1, 2])
    with pytest.raises(AssertionError):
        ToIterableDataset(ds, None)


def test_to_iterable_dataset_shards_over_loader_workers():
    ds = DatasetFromList(list(range(12)))
    it = common.ToIterableDataset(ds, InferenceSampler(len(ds)), shard_chunk_size=2)
    loader = torchdata.DataLoader(it, batch_size=2, num_workers=2, collate_fn=list)
    batches = list(loader)
    flat = [x for batch in batches for x in batch]
    # every element exactly once, although both workers run the sampler
    assert sorted(flat) == list(range(12))
    assert sorted(sorted(b) for b in batches) == [[i, i + 1] for i in range(0, 12, 2)]

    unsharded = ToIterableDataset(ds, InferenceSampler(len(ds)), shard_sampler=False)
    loader = torchdata.DataLoader(unsharded, batch_size=2, num_workers=2, collate_fn=list)
    flat = [x for batch in loader for x in batch]
    # without sharding each worker yields the whole sampler
    assert sorted(flat) == sorted(list(range(12)) * 2)


# -------------------------------------------------- AspectRatioGroupedDataset


def sized(i, w, h):
    return {"id": i, "width": w, "height": h}


def test_aspect_ratio_grouping_batches_by_orientation():
    items = [
        sized(0, 4, 3),
        sized(1, 3, 4),
        sized(2, 5, 1),
        sized(3, 2, 2),
        sized(4, 9, 8),
        sized(5, 1, 7),
        sized(6, 8, 2),
    ]
    grouped = AspectRatioGroupedDataset(items, 2)
    assert isinstance(grouped, torchdata.IterableDataset)
    batches = list(grouped)
    # wide images together; square ones go with the tall ones; leftovers are held back
    assert [[d["id"] for d in batch] for batch in batches] == [[0, 2], [1, 3], [4, 6]]
    assert batches[0][0] == sized(0, 4, 3)


def test_aspect_ratio_grouping_batch_size_one_and_too_few_elements():
    items = [sized(0, 4, 3), sized(1, 3, 4), sized(2, 5, 1)]
    assert [[d["id"] for d in b] for b in AspectRatioGroupedDataset(items, 1)] == [[0], [1], [2]]
    assert list(AspectRatioGroupedDataset(items, 3)) == []
    assert list(AspectRatioGroupedDataset([], 2)) == []


def test_aspect_ratio_grouping_requires_width_and_height():
    with pytest.raises(KeyError):
        list(AspectRatioGroupedDataset([{"width": 3}], 1))


def test_aspect_ratio_grouping_batches_are_independent_lists():
    items = [sized(i, 4, 3) for i in range(4)]
    grouped = AspectRatioGroupedDataset(items, 2)
    iterator = iter(grouped)
    first = next(iterator)
    second = next(iterator)
    assert [d["id"] for d in first] == [0, 1]
    assert [d["id"] for d in second] == [2, 3]
    with pytest.raises(StopIteration):
        next(iterator)
