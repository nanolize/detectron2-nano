# Copyright (c) Facebook, Inc. and its affiliates.
import itertools
import logging
import numpy as np
import operator
import pickle
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Union
import torch
import torch.utils.data as torchdata
from tabulate import tabulate
from termcolor import colored

from detectron2.config.config import configurable
from detectron2.structures.boxes import BoxMode
from detectron2.utils.comm import get_world_size
from detectron2.utils.env import seed_all_rng
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import _log_api_usage, log_first_n

from .catalog import DatasetCatalog, MetadataCatalog
from .common import AspectRatioGroupedDataset, DatasetFromList, MapDataset, ToIterableDataset
from .dataset_mapper import DatasetMapper
from .detection_utils import check_metadata_consistency
from .samplers import (
    InferenceSampler,
    RandomSubsetTrainingSampler,
    RepeatFactorTrainingSampler,
    TrainingSampler,
)

__all__ = [
    "build_batch_data_loader",
    "build_detection_train_loader",
    "build_detection_test_loader",
    "get_detection_dataset_dicts",
    "load_proposals_into_dataset",
    "print_instances_class_histogram",
]

logger = logging.getLogger(__name__)


def filter_images_with_only_crowd_annotations(dataset_dicts):
    kept = [x for x in dataset_dicts if any(ann.get("iscrowd", 0) == 0 for ann in x["annotations"])]
    logger.info(
        "Removed {} images with no usable annotations. {} images left.".format(
            len(dataset_dicts) - len(kept), len(kept)
        )
    )
    return kept


def filter_images_with_few_keypoints(dataset_dicts, min_keypoints_per_image):
    def visible_keypoints(dic):
        return sum(
            (np.array(ann["keypoints"][2::3]) > 0).sum()
            for ann in dic["annotations"]
            if "keypoints" in ann
        )

    kept = [x for x in dataset_dicts if visible_keypoints(x) >= min_keypoints_per_image]
    logger.info(
        "Removed {} images with fewer than {} keypoints.".format(
            len(dataset_dicts) - len(kept), min_keypoints_per_image
        )
    )
    return kept


def load_proposals_into_dataset(dataset_dicts, proposal_file):
    """Adds "proposal_boxes", "proposal_objectness_logits" (both sorted by descending logit)
    and "proposal_bbox_mode" to every record, from a pickle with "boxes", "objectness_logits",
    "ids" and optionally "bbox_mode"."""
    logger.info("Loading proposals from: {}".format(proposal_file))
    with PathManager.open(proposal_file, "rb") as f:
        proposals = pickle.load(f, encoding="latin1")

    # Detectron1 called these fields differently.
    for old, new in (("indexes", "ids"), ("scores", "objectness_logits")):
        if old in proposals:
            proposals[new] = proposals.pop(old)

    img_ids = {str(record["image_id"]) for record in dataset_dicts}
    id_to_index = {str(id): i for i, id in enumerate(proposals["ids"]) if str(id) in img_ids}
    bbox_mode = BoxMode(proposals["bbox_mode"]) if "bbox_mode" in proposals else BoxMode.XYXY_ABS

    for record in dataset_dicts:
        i = id_to_index[str(record["image_id"])]
        logits = proposals["objectness_logits"][i]
        order = logits.argsort()[::-1]
        record["proposal_boxes"] = proposals["boxes"][i][order]
        record["proposal_objectness_logits"] = logits[order]
        record["proposal_bbox_mode"] = bbox_mode
    return dataset_dicts


def print_instances_class_histogram(dataset_dicts, class_names):
    num_classes = len(class_names)
    histogram = np.zeros((num_classes,), dtype=int)
    for entry in dataset_dicts:
        classes = np.asarray(
            [x["category_id"] for x in entry["annotations"] if not x.get("iscrowd", 0)], dtype=int
        )
        if len(classes):
            assert classes.min() >= 0, f"Got an invalid category_id={classes.min()}"
            assert (
                classes.max() < num_classes
            ), f"Got an invalid category_id={classes.max()} for a dataset of {num_classes} classes"
        histogram += np.bincount(classes, minlength=num_classes)

    n_cols = min(6, num_classes * 2)
    cells = []
    for name, count in zip(class_names, histogram):
        cells += [name[:11] + ".." if len(name) > 13 else name, int(count)]
    total = int(histogram.sum())
    cells += [None] * (n_cols - len(cells) % n_cols)
    if num_classes > 1:
        cells += ["total", total]
    table = tabulate(
        itertools.zip_longest(*[cells[i::n_cols] for i in range(n_cols)]),
        headers=["category", "#instances"] * (n_cols // 2),
        tablefmt="pipe",
        numalign="left",
        stralign="center",
    )
    log_first_n(
        logging.INFO,
        "Distribution of instances among all {} categories:\n".format(num_classes)
        + colored(table, "cyan"),
        key="message",
    )


def get_detection_dataset_dicts(
    names,
    filter_empty=True,
    min_keypoints=0,
    proposal_files=None,
    check_consistency=True,
):
    """Loads and concatenates the named datasets' dicts, with the given filters applied.
    Datasets registered as torch datasets are returned as they are (concatenated)."""
    if isinstance(names, str):
        names = [names]
    assert len(names), names

    available_datasets = DatasetCatalog.keys()
    names_set = set(names)
    if not names_set.issubset(available_datasets):
        logger.warning(
            "The following dataset names are not registered in the DatasetCatalog: "
            f"{names_set - available_datasets}. "
            f"Available datasets are {available_datasets}"
        )

    dataset_dicts = [DatasetCatalog.get(name) for name in names]

    if isinstance(dataset_dicts[0], torchdata.Dataset):
        return (
            torchdata.ConcatDataset(dataset_dicts) if len(dataset_dicts) > 1 else dataset_dicts[0]
        )

    for name, dicts in zip(names, dataset_dicts):
        assert len(dicts), "Dataset '{}' is empty!".format(name)

    if proposal_files is not None:
        assert len(names) == len(proposal_files)
        dataset_dicts = [
            load_proposals_into_dataset(dicts, file)
            for dicts, file in zip(dataset_dicts, proposal_files)
        ]

    dataset_dicts = list(itertools.chain.from_iterable(dataset_dicts))

    if "annotations" in dataset_dicts[0]:
        if filter_empty:
            dataset_dicts = filter_images_with_only_crowd_annotations(dataset_dicts)
        if min_keypoints > 0:
            dataset_dicts = filter_images_with_few_keypoints(dataset_dicts, min_keypoints)
        if check_consistency:
            try:
                class_names = MetadataCatalog.get(names[0]).thing_classes
                check_metadata_consistency("thing_classes", names)
                print_instances_class_histogram(dataset_dicts, class_names)
            except AttributeError:  # the dataset has no class names
                pass

    assert len(dataset_dicts), "No valid data found in {}.".format(",".join(names))
    return dataset_dicts


def build_batch_data_loader(
    dataset,
    sampler,
    total_batch_size,
    *,
    aspect_ratio_grouping=False,
    num_workers=0,
    collate_fn=None,
    drop_last: bool = True,
    single_gpu_batch_size=None,
    prefetch_factor=2,
    persistent_workers=False,
    pin_memory=False,
    seed=None,
    **kwargs,
):
    """total_batch_size is over all workers of the job and single_gpu_batch_size for this
    one: give exactly one of them. With aspect_ratio_grouping the result is an iterable of
    batches whose images all are landscape or all portrait, and no DataLoader."""
    if single_gpu_batch_size:
        if total_batch_size:
            raise ValueError(
                """total_batch_size and single_gpu_batch_size are mutually incompatible.
                Please specify only one. """
            )
        batch_size = single_gpu_batch_size
    else:
        world_size = get_world_size()
        assert (
            total_batch_size > 0 and total_batch_size % world_size == 0
        ), "Total batch size ({}) must be divisible by the number of gpus ({}).".format(
            total_batch_size, world_size
        )
        batch_size = total_batch_size // world_size
    logger.info("Making batched data loader with batch_size=%d", batch_size)

    if isinstance(dataset, torchdata.IterableDataset):
        assert sampler is None, "sampler must be None if dataset is IterableDataset"
    else:
        dataset = ToIterableDataset(dataset, sampler, shard_chunk_size=batch_size)

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    loader_args = dict(
        num_workers=num_workers,
        worker_init_fn=worker_init_reset_seed,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        generator=generator,
        **kwargs,
    )
    if not aspect_ratio_grouping:
        return torchdata.DataLoader(
            dataset,
            batch_size=batch_size,
            drop_last=drop_last,
            collate_fn=trivial_batch_collator if collate_fn is None else collate_fn,
            **loader_args,
        )
    assert drop_last, "Aspect ratio grouping will drop incomplete batches."
    # The loader hands out single elements; batches are formed by the grouping.
    data_loader = AspectRatioGroupedDataset(
        torchdata.DataLoader(dataset, collate_fn=operator.itemgetter(0), **loader_args), batch_size
    )
    return data_loader if collate_fn is None else MapDataset(data_loader, collate_fn)


def _get_train_datasets_repeat_factors(cfg) -> Dict[str, float]:
    repeat_factors = cfg.DATASETS.TRAIN_REPEAT_FACTOR
    assert all(len(tup) == 2 for tup in repeat_factors)
    name_to_weight = defaultdict(lambda: 1, dict(repeat_factors))
    unrecognized = set(name_to_weight.keys()) - set(cfg.DATASETS.TRAIN)
    assert not unrecognized, f"unrecognized datasets: {unrecognized}"
    logger.info(f"Found repeat factors: {list(name_to_weight.items())}")
    return name_to_weight


def _train_dataset_dicts(cfg, names):
    return get_detection_dataset_dicts(
        names,
        filter_empty=cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS,
        min_keypoints=(
            cfg.MODEL.ROI_KEYPOINT_HEAD.MIN_KEYPOINTS_PER_IMAGE if cfg.MODEL.KEYPOINT_ON else 0
        ),
        proposal_files=cfg.DATASETS.PROPOSAL_FILES_TRAIN if cfg.MODEL.LOAD_PROPOSALS else None,
    )


def _build_weighted_sampler(cfg, enable_category_balance=False):
    """A RepeatFactorTrainingSampler that repeats each image by its dataset's factor,
    times its category-frequency factor (normalized to a minimum of 1) when asked."""
    dataset_factors = _get_train_datasets_repeat_factors(cfg)
    dicts_per_dataset = {name: _train_dataset_dicts(cfg, [name]) for name in cfg.DATASETS.TRAIN}
    repeat_factors = torch.tensor(
        [dataset_factors[name] for name in cfg.DATASETS.TRAIN for _ in dicts_per_dataset[name]]
    )
    kind = "WeightedTrainingSampler"
    if enable_category_balance:
        category_factors = torch.cat(
            [
                RepeatFactorTrainingSampler.repeat_factors_from_category_frequency(
                    dicts, cfg.DATALOADER.REPEAT_THRESHOLD, sqrt=cfg.DATALOADER.REPEAT_SQRT
                )
                for dicts in dicts_per_dataset.values()
            ]
        )
        repeat_factors = category_factors * repeat_factors
        repeat_factors = repeat_factors / torch.min(repeat_factors)
        kind = "WeightedCategoryTrainingSampler"
    logger.info("Using {} with repeat_factors={}".format(kind, cfg.DATASETS.TRAIN_REPEAT_FACTOR))
    return RepeatFactorTrainingSampler(repeat_factors)


def _train_loader_from_config(cfg, mapper=None, *, dataset=None, sampler=None):
    if dataset is None:
        dataset = _train_dataset_dicts(cfg, cfg.DATASETS.TRAIN)
        _log_api_usage("dataset." + cfg.DATASETS.TRAIN[0])

    if mapper is None:
        mapper = DatasetMapper(cfg, True)

    if sampler is None:
        sampler_name = cfg.DATALOADER.SAMPLER_TRAIN
        if isinstance(dataset, torchdata.IterableDataset):
            logger.info("Not using any sampler since the dataset is IterableDataset.")
        else:
            logger.info("Using training sampler {}".format(sampler_name))
            if sampler_name == "TrainingSampler":
                sampler = TrainingSampler(len(dataset), seed=cfg.SEED)
            elif sampler_name == "RepeatFactorTrainingSampler":
                repeat_factors = RepeatFactorTrainingSampler.repeat_factors_from_category_frequency(
                    dataset, cfg.DATALOADER.REPEAT_THRESHOLD, sqrt=cfg.DATALOADER.REPEAT_SQRT
                )
                sampler = RepeatFactorTrainingSampler(repeat_factors, seed=cfg.SEED)
            elif sampler_name == "RandomSubsetTrainingSampler":
                sampler = RandomSubsetTrainingSampler(
                    len(dataset), cfg.DATALOADER.RANDOM_SUBSET_RATIO
                )
            elif sampler_name == "WeightedTrainingSampler":
                sampler = _build_weighted_sampler(cfg)
            elif sampler_name == "WeightedCategoryTrainingSampler":
                sampler = _build_weighted_sampler(cfg, enable_category_balance=True)
            else:
                raise ValueError("Unknown training sampler: {}".format(sampler_name))

    return {
        "dataset": dataset,
        "sampler": sampler,
        "mapper": mapper,
        "total_batch_size": cfg.SOLVER.IMS_PER_BATCH,
        "aspect_ratio_grouping": cfg.DATALOADER.ASPECT_RATIO_GROUPING,
        "num_workers": cfg.DATALOADER.NUM_WORKERS,
    }


def _map_style_or_iterable(dataset, mapper, sampler, default_sampler):
    if isinstance(dataset, list):
        dataset = DatasetFromList(dataset, copy=False)
    if mapper is not None:
        dataset = MapDataset(dataset, mapper)
    if isinstance(dataset, torchdata.IterableDataset):
        assert sampler is None, "sampler must be None if dataset is IterableDataset"
    elif sampler is None:
        sampler = default_sampler(len(dataset))
    return dataset, sampler


@configurable(from_config=_train_loader_from_config)
def build_detection_train_loader(
    dataset,
    *,
    mapper,
    sampler=None,
    total_batch_size,
    aspect_ratio_grouping=True,
    num_workers=0,
    collate_fn=None,
    **kwargs,
):
    """Also callable as (cfg, mapper=None, *, dataset=None, sampler=None). kwargs go on to
    build_batch_data_loader."""
    dataset, sampler = _map_style_or_iterable(dataset, mapper, sampler, TrainingSampler)
    if sampler is not None:
        assert isinstance(sampler, torchdata.Sampler), f"Expect a Sampler but got {type(sampler)}"
    return build_batch_data_loader(
        dataset,
        sampler,
        total_batch_size,
        aspect_ratio_grouping=aspect_ratio_grouping,
        num_workers=num_workers,
        collate_fn=collate_fn,
        **kwargs,
    )


def _test_loader_from_config(cfg, dataset_name, mapper=None):
    if isinstance(dataset_name, str):
        dataset_name = [dataset_name]

    dataset = get_detection_dataset_dicts(
        dataset_name,
        filter_empty=False,
        proposal_files=(
            [
                cfg.DATASETS.PROPOSAL_FILES_TEST[list(cfg.DATASETS.TEST).index(x)]
                for x in dataset_name
            ]
            if cfg.MODEL.LOAD_PROPOSALS
            else None
        ),
    )
    if mapper is None:
        mapper = DatasetMapper(cfg, False)
    return {
        "dataset": dataset,
        "mapper": mapper,
        "num_workers": cfg.DATALOADER.NUM_WORKERS,
        "sampler": (
            None
            if isinstance(dataset, torchdata.IterableDataset)
            else InferenceSampler(len(dataset))
        ),
    }


@configurable(from_config=_test_loader_from_config)
def build_detection_test_loader(
    dataset: Union[List[Any], torchdata.Dataset],
    *,
    mapper: Callable[[Dict[str, Any]], Any],
    sampler: Optional[torchdata.Sampler] = None,
    batch_size: int = 1,
    num_workers: int = 0,
    collate_fn: Optional[Callable[[List[Any]], Any]] = None,
) -> torchdata.DataLoader:
    """Also callable as (cfg, dataset_name, mapper=None). Keeps the dataset's order and
    drops nothing."""
    dataset, sampler = _map_style_or_iterable(dataset, mapper, sampler, InferenceSampler)
    return torchdata.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=False,
        num_workers=num_workers,
        collate_fn=trivial_batch_collator if collate_fn is None else collate_fn,
    )


def trivial_batch_collator(batch):
    return batch


def worker_init_reset_seed(worker_id):
    seed_all_rng(torch.initial_seed() % 2**31 + worker_id)
