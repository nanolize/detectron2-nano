import logging
import pickle
import re

import numpy as np
import pytest
from torch.utils import data as torchdata

from detectron2.config import get_cfg
from detectron2.data import (
    DatasetCatalog,
    DatasetFromList,
    MetadataCatalog,
    ToIterableDataset,
    build_batch_data_loader,
    build_detection_test_loader,
    build_detection_train_loader,
    get_detection_dataset_dicts,
    load_proposals_into_dataset,
    print_instances_class_histogram,
)
from detectron2.data import build
from detectron2.data.samplers import InferenceSampler, TrainingSampler
from detectron2.structures import BoxMode

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def table_rows(caplog):
    """The cells of every table row that was logged, without colour codes."""
    rows = []
    for record in caplog.records:
        for line in ANSI.sub("", record.getMessage()).splitlines():
            if line.startswith("|"):
                rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def flat(loader):
    return [x for batch in loader for x in batch]


def identity(x):
    return x


class Endless(torchdata.IterableDataset):
    def __iter__(self):
        while True:
            yield 1


# ------------------------------------------------ load_proposals_into_dataset


def write_proposals(tmp_path, content, name="proposals.pkl"):
    path = tmp_path / name
    with open(str(path), "wb") as f:
        pickle.dump(content, f)
    return str(path)


def test_load_proposals_sorts_by_score_and_matches_ids(tmp_path):
    path = write_proposals(
        tmp_path,
        {
            "ids": [7, "9", 11],
            "boxes": [
                np.array([[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0], [4.0, 4.0, 5.0, 5.0]]),
                np.array([[1.0, 1.0, 2.0, 2.0]]),
                np.array([[9.0, 9.0, 9.0, 9.0]]),
            ],
            "objectness_logits": [np.array([0.1, 0.9, 0.5]), np.array([0.3]), np.array([0.2])],
        },
    )
    dicts = [{"image_id": "9"}, {"image_id": 7}]
    out = load_proposals_into_dataset(dicts, path)
    assert len(out) == 2
    assert [d["image_id"] for d in out] == ["9", 7]
    assert out[0]["proposal_boxes"].tolist() == [[1.0, 1.0, 2.0, 2.0]]
    assert out[0]["proposal_objectness_logits"].tolist() == [0.3]
    assert out[1]["proposal_boxes"].tolist() == [
        [2.0, 2.0, 3.0, 3.0],
        [4.0, 4.0, 5.0, 5.0],
        [0.0, 0.0, 1.0, 1.0],
    ]
    assert out[1]["proposal_objectness_logits"].tolist() == [0.9, 0.5, 0.1]
    assert out[0]["proposal_bbox_mode"] == BoxMode.XYXY_ABS
    assert out[1]["proposal_bbox_mode"] == BoxMode.XYXY_ABS
    # the records that were passed in carry the proposals as well
    assert dicts[1]["proposal_objectness_logits"].tolist() == [0.9, 0.5, 0.1]


def test_load_proposals_old_key_names_and_bbox_mode(tmp_path):
    path = write_proposals(
        tmp_path,
        {
            "indexes": [1],
            "boxes": [np.array([[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0]])],
            "scores": [np.array([1.0, 2.0])],
            "bbox_mode": 1,
        },
    )
    out = build.load_proposals_into_dataset([{"image_id": 1}], path)
    assert out[0]["proposal_boxes"].tolist() == [[2.0, 2.0, 3.0, 3.0], [0.0, 0.0, 1.0, 1.0]]
    assert out[0]["proposal_objectness_logits"].tolist() == [2.0, 1.0]
    assert out[0]["proposal_bbox_mode"] == BoxMode.XYWH_ABS


def test_load_proposals_empty_dataset_and_missing_image(tmp_path):
    path = write_proposals(
        tmp_path,
        {"ids": [1], "boxes": [np.zeros((1, 4))], "objectness_logits": [np.array([1.0])]},
    )
    assert load_proposals_into_dataset([], path) == []
    with pytest.raises(KeyError):
        load_proposals_into_dataset([{"image_id": 2}], path)
    with pytest.raises(OSError):
        load_proposals_into_dataset([{"image_id": 1}], str(tmp_path / "missing.pkl"))


# -------------------------------------------- print_instances_class_histogram


def test_class_histogram_counts_non_crowd_instances(caplog):
    dicts = [
        {
            "annotations": [
                {"category_id": 0},
                {"category_id": 2},
                {"category_id": 2, "iscrowd": 1},
                {"category_id": 2, "iscrowd": 0},
            ]
        },
        {"annotations": []},
        {"annotations": [{"category_id": 0}]},
    ]
    with caplog.at_level(logging.INFO):
        result = print_instances_class_histogram(
            dicts, ["nl_hist_a", "nl_hist_a_very_long_name", "nl_hist_c"]
        )
    assert result is None
    messages = [ANSI.sub("", r.getMessage()) for r in caplog.records]
    assert any(
        m.startswith("Distribution of instances among all 3 categories:\n") for m in messages
    )
    assert [r.levelno for r in caplog.records] == [logging.INFO]
    rows = table_rows(caplog)
    assert rows[0] == ["category", "#instances"] * 3
    assert rows[2] == ["nl_hist_a", "2", "nl_hist_a_v..", "0", "nl_hist_c", "2"]
    assert rows[-1] == ["total", "4", "", "", "", ""]


def test_class_histogram_single_class_has_no_total(caplog):
    with caplog.at_level(logging.INFO):
        build.print_instances_class_histogram(
            [{"annotations": [{"category_id": 0}]}], ["nl_hist_only"]
        )
    messages = [ANSI.sub("", r.getMessage()) for r in caplog.records]
    assert any(
        m.startswith("Distribution of instances among all 1 categories:\n") for m in messages
    )
    rows = table_rows(caplog)
    assert rows[0] == ["category", "#instances"]
    assert rows[2] == ["nl_hist_only", "1"]
    assert all("total" not in row for row in rows)


def test_class_histogram_wraps_after_three_classes(caplog):
    names = ["nl_w%d" % i for i in range(4)]
    dicts = [{"annotations": [{"category_id": i} for i in (0, 1, 1, 3, 3, 3)]}]
    with caplog.at_level(logging.INFO):
        print_instances_class_histogram(dicts, names)
    rows = table_rows(caplog)
    assert rows[0] == ["category", "#instances"] * 3
    assert rows[2] == ["nl_w0", "1", "nl_w1", "2", "nl_w2", "0"]
    assert rows[3] == ["nl_w3", "3", "", "", "", ""]
    assert rows[4] == ["total", "6", "", "", "", ""]
    assert len(rows) == 5


def test_class_histogram_rejects_category_ids_out_of_range():
    with pytest.raises(AssertionError) as info:
        print_instances_class_histogram([{"annotations": [{"category_id": 2}]}], ["a", "b"])
    assert str(info.value) == "Got an invalid category_id=2 for a dataset of 2 classes"
    with pytest.raises(AssertionError) as info:
        print_instances_class_histogram([{"annotations": [{"category_id": -1}]}], ["a", "b"])
    assert str(info.value) == "Got an invalid category_id=-1"


# ------------------------------------------------ get_detection_dataset_dicts


def anno(category_id=0, **extra):
    return dict({"category_id": category_id, "bbox": [0, 0, 1, 1]}, **extra)


@pytest.fixture
def catalog():
    names = []

    def register(name, dicts):
        DatasetCatalog.register(name, lambda: dicts)
        names.append(name)
        return name

    yield register
    for name in names:
        DatasetCatalog.remove(name)


def test_get_dataset_dicts_filters_images_without_usable_annotations(catalog):
    dicts = [
        {"image_id": 0, "annotations": [anno()]},
        {"image_id": 1, "annotations": []},
        {"image_id": 2, "annotations": [anno(iscrowd=1)]},
        {"image_id": 3, "annotations": [anno(iscrowd=1), anno(iscrowd=0)]},
    ]
    name = catalog("nl_dd_filter", dicts)
    out = get_detection_dataset_dicts(name)
    assert [d["image_id"] for d in out] == [0, 3]
    out = get_detection_dataset_dicts([name], filter_empty=False)
    assert [d["image_id"] for d in out] == [0, 1, 2, 3]
    out = build.get_detection_dataset_dicts((name,))
    assert [d["image_id"] for d in out] == [0, 3]


def test_get_dataset_dicts_min_keypoints(catalog):
    dicts = [
        {"image_id": 0, "annotations": [anno(keypoints=[1, 1, 2, 2, 2, 1, 0, 0, 0])]},
        {"image_id": 1, "annotations": [anno(keypoints=[1, 1, 2, 0, 0, 0, 0, 0, 0])]},
        {"image_id": 2, "annotations": [anno()]},
        {
            "image_id": 3,
            "annotations": [anno(keypoints=[1, 1, 1, 0, 0, 0]), anno(keypoints=[1, 1, 2, 0, 0, 0])],
        },
    ]
    name = catalog("nl_dd_keypoints", dicts)
    assert [d["image_id"] for d in get_detection_dataset_dicts(name)] == [0, 1, 2, 3]
    out = get_detection_dataset_dicts(name, min_keypoints=2)
    assert [d["image_id"] for d in out] == [0, 3]
    out = get_detection_dataset_dicts(name, min_keypoints=1)
    assert [d["image_id"] for d in out] == [0, 1, 3]
    with pytest.raises(AssertionError) as info:
        get_detection_dataset_dicts(name, min_keypoints=3)
    assert str(info.value) == "No valid data found in nl_dd_keypoints."


def test_get_dataset_dicts_concatenates_datasets_in_order(catalog):
    first = catalog("nl_dd_first", [{"image_id": 0, "annotations": [anno()]}])
    second = catalog(
        "nl_dd_second",
        [{"image_id": 1, "annotations": []}, {"image_id": 2, "annotations": [anno(1)]}],
    )
    out = get_detection_dataset_dicts([second, first])
    assert [d["image_id"] for d in out] == [2, 0]
    out = get_detection_dataset_dicts([second, first], filter_empty=False)
    assert [d["image_id"] for d in out] == [1, 2, 0]


def test_get_dataset_dicts_without_annotations_is_not_filtered(catalog):
    name = catalog("nl_dd_plain", [{"file_name": "a"}, {"file_name": "b"}])
    out = get_detection_dataset_dicts(name, min_keypoints=5)
    assert out == [{"file_name": "a"}, {"file_name": "b"}]


def test_get_dataset_dicts_errors(catalog):
    with pytest.raises(AssertionError):
        get_detection_dataset_dicts([])
    with pytest.raises(KeyError):
        get_detection_dataset_dicts("nl_dd_never_registered")
    name = catalog("nl_dd_empty", [])
    with pytest.raises(AssertionError) as info:
        get_detection_dataset_dicts(name)
    assert str(info.value) == "Dataset 'nl_dd_empty' is empty!"
    crowd = catalog("nl_dd_crowd", [{"image_id": 0, "annotations": [anno(iscrowd=1)]}])
    with pytest.raises(AssertionError) as info:
        get_detection_dataset_dicts([crowd, crowd])
    assert str(info.value) == "No valid data found in nl_dd_crowd,nl_dd_crowd."


def test_get_dataset_dicts_loads_proposals(catalog, tmp_path):
    name = catalog("nl_dd_proposals", [{"image_id": 4, "annotations": [anno()]}])
    path = write_proposals(
        tmp_path,
        {
            "ids": [4],
            "boxes": [np.array([[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0]])],
            "objectness_logits": [np.array([1.0, 2.0])],
        },
    )
    out = get_detection_dataset_dicts([name], proposal_files=[path])
    assert len(out) == 1
    assert out[0]["proposal_boxes"].tolist() == [[2.0, 2.0, 3.0, 3.0], [0.0, 0.0, 1.0, 1.0]]
    assert out[0]["proposal_objectness_logits"].tolist() == [2.0, 1.0]
    assert out[0]["proposal_bbox_mode"] == BoxMode.XYXY_ABS
    with pytest.raises(AssertionError):
        get_detection_dataset_dicts([name], proposal_files=[path, path])


def test_get_dataset_dicts_checks_class_names_of_all_datasets(catalog, caplog):
    first = catalog("nl_dd_meta_a", [{"image_id": 0, "annotations": [anno(1)]}])
    second = catalog("nl_dd_meta_b", [{"image_id": 1, "annotations": [anno(0)]}])
    MetadataCatalog.get(first).set(thing_classes=["nl_cat", "nl_dog"])
    MetadataCatalog.get(second).set(thing_classes=["nl_cat", "nl_bird"])
    with pytest.raises(ValueError) as info:
        get_detection_dataset_dicts([first, second])
    assert str(info.value) == "Datasets have different metadata 'thing_classes'!"
    out = get_detection_dataset_dicts([first, second], check_consistency=False)
    assert [d["image_id"] for d in out] == [0, 1]
    with caplog.at_level(logging.INFO):
        out = get_detection_dataset_dicts([first])
    assert [d["image_id"] for d in out] == [0]
    assert ["nl_cat", "0", "nl_dog", "1"] in table_rows(caplog)


def test_get_dataset_dicts_returns_torch_datasets_as_they_are(catalog):
    one = DatasetFromList([1, 2, 3])
    two = DatasetFromList([4, 5])
    first = catalog("nl_dd_torch_a", one)
    second = catalog("nl_dd_torch_b", two)
    out = get_detection_dataset_dicts(first)
    assert isinstance(out, DatasetFromList)
    assert [out[i] for i in range(len(out))] == [1, 2, 3]
    out = get_detection_dataset_dicts([first, second])
    assert isinstance(out, torchdata.ConcatDataset)
    assert [out[i] for i in range(len(out))] == [1, 2, 3, 4, 5]


# ---------------------------------------------------- build_batch_data_loader


def test_batch_loader_batches_in_sampler_order():
    ds = DatasetFromList(list(range(10)))
    loader = build_batch_data_loader(ds, InferenceSampler(len(ds)), 4)
    batches = list(loader)
    assert batches == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert len(loader) == 2

    loader = build.build_batch_data_loader(ds, InferenceSampler(len(ds)), 4, drop_last=False)
    assert list(loader) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert len(loader) == 3


def test_batch_loader_single_gpu_batch_size_and_collate():
    ds = DatasetFromList(list(range(6)))
    loader = build_batch_data_loader(
        ds, InferenceSampler(len(ds)), None, single_gpu_batch_size=3, collate_fn=sum
    )
    assert list(loader) == [3, 12]
    loader = build_batch_data_loader(ds, InferenceSampler(len(ds)), 0, single_gpu_batch_size=6)
    assert list(loader) == [[0, 1, 2, 3, 4, 5]]


def test_batch_loader_batch_size_arguments_are_checked():
    ds = DatasetFromList(list(range(6)))
    sampler = InferenceSampler(len(ds))
    with pytest.raises(ValueError, match="mutually incompatible"):
        build_batch_data_loader(ds, sampler, 2, single_gpu_batch_size=2)
    with pytest.raises(AssertionError) as info:
        build_batch_data_loader(ds, sampler, 0)
    assert str(info.value) == "Total batch size (0) must be divisible by the number of gpus (1)."


def test_batch_loader_iterable_dataset_takes_no_sampler():
    ds = DatasetFromList(list(range(6)))
    iterable = ToIterableDataset(ds, InferenceSampler(len(ds)))
    with pytest.raises(AssertionError) as info:
        build_batch_data_loader(iterable, InferenceSampler(len(ds)), 2)
    assert str(info.value) == "sampler must be None if dataset is IterableDataset"
    loader = build_batch_data_loader(iterable, None, 2)
    assert list(loader) == [[0, 1], [2, 3], [4, 5]]


def test_batch_loader_aspect_ratio_grouping():
    items = [
        {"id": 0, "width": 4, "height": 3},
        {"id": 1, "width": 3, "height": 4},
        {"id": 2, "width": 5, "height": 1},
        {"id": 3, "width": 2, "height": 2},
        {"id": 4, "width": 9, "height": 8},
    ]
    ds = DatasetFromList(items)
    loader = build_batch_data_loader(
        ds, InferenceSampler(len(ds)), 2, aspect_ratio_grouping=True
    )
    batches = list(loader)
    assert [[d["id"] for d in b] for b in batches] == [[0, 2], [1, 3]]
    assert batches[1][1] == {"id": 3, "width": 2, "height": 2}

    loader = build_batch_data_loader(
        ds,
        InferenceSampler(len(ds)),
        2,
        aspect_ratio_grouping=True,
        collate_fn=lambda batch: tuple(d["id"] for d in batch),
    )
    assert list(loader) == [(0, 2), (1, 3)]

    with pytest.raises(AssertionError) as info:
        build_batch_data_loader(
            ds, InferenceSampler(len(ds)), 2, aspect_ratio_grouping=True, drop_last=False
        )
    assert str(info.value) == "Aspect ratio grouping will drop incomplete batches."


def test_batch_loader_with_workers_yields_every_element_once():
    ds = DatasetFromList(list(range(21)))
    sampler = InferenceSampler(len(ds))
    loader = build_batch_data_loader(ds, sampler, 4, num_workers=2, drop_last=False)
    batches = list(loader)
    assert len(batches) == len(loader)
    assert sorted(flat(batches)) == list(range(21))
    loader = build_batch_data_loader(ds, sampler, 4, num_workers=2)
    batches = list(loader)
    assert all(len(b) == 4 for b in batches)
    assert len(batches) == len(loader)
    assert sorted(flat(batches)) == list(range(20))


def test_batch_loader_seed_makes_shuffled_training_data_repeatable():
    ds = DatasetFromList(list(range(8)))
    first = build_batch_data_loader(ds, TrainingSampler(len(ds), seed=3), 4, seed=5)
    second = build_batch_data_loader(ds, TrainingSampler(len(ds), seed=3), 4, seed=5)
    a = [next(it) for it in [iter(first)] for _ in range(4)]
    b = [next(it) for it in [iter(second)] for _ in range(4)]
    assert a == b
    assert sorted(a[0] + a[1]) == list(range(8))
    assert sorted(a[2] + a[3]) == list(range(8))


# ----------------------------------------------- build_detection_train_loader


def test_train_loader_from_list_with_mapper_and_sampler():
    dicts = [{"v": i, "width": 2, "height": 1} for i in range(6)]
    loader = build_detection_train_loader(
        dicts,
        mapper=lambda d: d["v"] * 10,
        sampler=InferenceSampler(len(dicts)),
        total_batch_size=2,
        aspect_ratio_grouping=False,
    )
    assert list(loader) == [[0, 10], [20, 30], [40, 50]]


def test_train_loader_default_sampler_is_an_endless_shuffle():
    dicts = [{"v": i, "width": 2, "height": 1} for i in range(5)]
    loader = build.build_detection_train_loader(
        dicts, mapper=lambda d: d["v"], total_batch_size=5, aspect_ratio_grouping=False
    )
    iterator = iter(loader)
    batches = [next(iterator) for _ in range(3)]
    # every pass over the data is a permutation of it
    assert [sorted(b) for b in batches] == [[0, 1, 2, 3, 4]] * 3


def test_train_loader_groups_by_aspect_ratio_by_default():
    dicts = [
        {"v": 0, "width": 4, "height": 3},
        {"v": 1, "width": 3, "height": 4},
        {"v": 2, "width": 5, "height": 1},
        {"v": 3, "width": 2, "height": 9},
    ]
    loader = build_detection_train_loader(
        dicts, mapper=None, sampler=InferenceSampler(len(dicts)), total_batch_size=2
    )
    assert [[d["v"] for d in b] for b in loader] == [[0, 2], [1, 3]]
    loader = build_detection_train_loader(
        dicts,
        mapper=None,
        sampler=InferenceSampler(len(dicts)),
        total_batch_size=2,
        collate_fn=lambda batch: sum(d["v"] for d in batch),
    )
    assert list(loader) == [2, 4]


def test_train_loader_mapper_none_results_are_replaced():
    dicts = [{"v": i} for i in range(4)]
    loader = build_detection_train_loader(
        dicts,
        mapper=lambda d: None if d["v"] == 1 else d["v"],
        sampler=InferenceSampler(len(dicts)),
        total_batch_size=4,
        aspect_ratio_grouping=False,
    )
    batches = list(loader)
    assert len(batches) == 1
    assert batches[0][0] == 0
    assert batches[0][1] in (0, 2, 3)
    assert batches[0][2:] == [2, 3]


def test_train_loader_sampler_checks():
    dicts = [{"v": i} for i in range(4)]
    with pytest.raises(AssertionError) as info:
        build_detection_train_loader(
            dicts, mapper=identity, sampler=[0, 1], total_batch_size=2, aspect_ratio_grouping=False
        )
    assert str(info.value) == "Expect a Sampler but got <class 'list'>"
    with pytest.raises(AssertionError) as info:
        build_detection_train_loader(
            Endless(),
            mapper=identity,
            sampler=InferenceSampler(4),
            total_batch_size=2,
            aspect_ratio_grouping=False,
        )
    assert str(info.value) == "sampler must be None if dataset is IterableDataset"


def test_train_loader_iterable_dataset():
    loader = build_detection_train_loader(
        Endless(), mapper=lambda x: x + 1, total_batch_size=3, aspect_ratio_grouping=False
    )
    iterator = iter(loader)
    assert next(iterator) == [2, 2, 2]
    assert next(iterator) == [2, 2, 2]


def test_train_loader_from_cfg(catalog):
    name = catalog("nl_train_cfg", [{"v": i, "annotations": [anno()]} for i in range(4)])
    cfg = get_cfg()
    cfg.merge_from_list(
        ["DATASETS.TRAIN", (name,), "SOLVER.IMS_PER_BATCH", 4, "DATALOADER.NUM_WORKERS", 0]
    )
    loader = build_detection_train_loader(
        cfg, mapper=lambda d: d["v"], aspect_ratio_grouping=False
    )
    iterator = iter(loader)
    assert sorted(next(iterator)) == [0, 1, 2, 3]
    assert sorted(next(iterator)) == [0, 1, 2, 3]

    cfg.merge_from_list(["DATALOADER.SAMPLER_TRAIN", "NoSuchSampler"])
    with pytest.raises(ValueError) as info:
        build_detection_train_loader(cfg, mapper=lambda d: d["v"])
    assert str(info.value) == "Unknown training sampler: NoSuchSampler"


def test_train_loader_from_cfg_drops_images_without_annotations(catalog):
    dicts = [
        {"v": 0, "annotations": [anno()]},
        {"v": 1, "annotations": []},
        {"v": 2, "annotations": [anno()]},
    ]
    name = catalog("nl_train_cfg_filter", dicts)
    cfg = get_cfg()
    cfg.merge_from_list(
        ["DATASETS.TRAIN", (name,), "SOLVER.IMS_PER_BATCH", 2, "DATALOADER.NUM_WORKERS", 0]
    )
    loader = build_detection_train_loader(
        cfg, mapper=lambda d: d["v"], aspect_ratio_grouping=False
    )
    iterator = iter(loader)
    assert [sorted(next(iterator)) for _ in range(3)] == [[0, 2]] * 3

    cfg.merge_from_list(["DATALOADER.FILTER_EMPTY_ANNOTATIONS", False])
    loader = build_detection_train_loader(
        cfg, mapper=lambda d: d["v"], total_batch_size=3, aspect_ratio_grouping=False
    )
    assert sorted(next(iter(loader))) == [0, 1, 2]


# ------------------------------------------------ build_detection_test_loader


def test_test_loader_defaults_to_single_elements_in_order():
    dicts = [{"v": i} for i in range(4)]
    loader = build_detection_test_loader(dicts, mapper=lambda d: d["v"] + 1)
    assert isinstance(loader, torchdata.DataLoader)
    assert len(loader) == 4
    assert list(loader) == [[1], [2], [3], [4]]
    # a second pass gives the same
    assert list(loader) == [[1], [2], [3], [4]]


def test_test_loader_batch_size_keeps_last_incomplete_batch():
    dicts = [{"v": i} for i in range(5)]
    loader = build.build_detection_test_loader(dicts, mapper=None, batch_size=2)
    assert list(loader) == [[{"v": 0}, {"v": 1}], [{"v": 2}, {"v": 3}], [{"v": 4}]]
    assert len(loader) == 3
    loader = build_detection_test_loader(
        dicts, mapper=lambda d: d["v"], batch_size=5, collate_fn=tuple
    )
    assert list(loader) == [(0, 1, 2, 3, 4)]
    loader = build_detection_test_loader(dicts, mapper=lambda d: d["v"], batch_size=8)
    assert list(loader) == [[0, 1, 2, 3, 4]]


def test_test_loader_sampler_and_datasets():
    ds = DatasetFromList(list(range(6)))
    loader = build_detection_test_loader(
        ds, mapper=identity, sampler=torchdata.SequentialSampler(range(2)), batch_size=2
    )
    assert list(loader) == [[0, 1]]

    iterable = ToIterableDataset(ds, InferenceSampler(len(ds)))
    loader = build_detection_test_loader(iterable, mapper=lambda x: x * 2, batch_size=4)
    assert list(loader) == [[0, 2, 4, 6], [8, 10]]
    with pytest.raises(AssertionError) as info:
        build_detection_test_loader(iterable, mapper=identity, sampler=InferenceSampler(6))
    assert str(info.value) == "sampler must be None if dataset is IterableDataset"


def test_test_loader_with_workers_covers_the_dataset():
    ds = DatasetFromList(list(range(13)))
    loader = build_detection_test_loader(ds, mapper=identity, batch_size=3, num_workers=2)
    batches = list(loader)
    assert batches == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12]]


def test_test_loader_from_cfg_keeps_images_without_annotations(catalog):
    dicts = [{"v": 0, "annotations": [anno()]}, {"v": 1, "annotations": []}]
    name = catalog("nl_test_cfg", dicts)
    cfg = get_cfg()
    cfg.merge_from_list(["DATALOADER.NUM_WORKERS", 0])
    loader = build_detection_test_loader(cfg, name, mapper=lambda d: d["v"])
    assert list(loader) == [[0], [1]]
    loader = build_detection_test_loader(cfg, [name], mapper=lambda d: d["v"], batch_size=2)
    assert list(loader) == [[0, 1]]
