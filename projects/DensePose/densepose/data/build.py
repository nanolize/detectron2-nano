# Copyright (c) Facebook, Inc. and its affiliates.
import itertools
import logging
import numpy as np
from collections import UserDict, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple
import torch
from torch.utils.data.dataset import Dataset

from detectron2.config.config import CfgNode
from detectron2.data.build import build_detection_test_loader as d2_build_detection_test_loader
from detectron2.data.build import build_detection_train_loader as d2_build_detection_train_loader
from detectron2.data.build import (
    load_proposals_into_dataset,
    print_instances_class_histogram,
    trivial_batch_collator,
    worker_init_reset_seed,
)
from detectron2.data.catalog import DatasetCatalog, Metadata, MetadataCatalog
from detectron2.data.samplers.distributed_sampler import TrainingSampler
from detectron2.utils.comm import get_world_size

from densepose.config import get_bootstrap_dataset_config
from densepose.modeling.build import build_densepose_embedder

from .combined_loader import CombinedDataLoader, Loader
from .dataset_mapper import DatasetMapper
from .datasets.coco import DENSEPOSE_CSE_KEYS_WITHOUT_MASK, DENSEPOSE_IUV_KEYS_WITHOUT_MASK
from .datasets.dataset_type import DatasetType
from .inference_based_loader import InferenceBasedLoader, ScoreBasedFilter
from .samplers import (
    DensePoseConfidenceBasedSampler,
    DensePoseCSEConfidenceBasedSampler,
    DensePoseCSEUniformSampler,
    DensePoseUniformSampler,
    MaskFromDensePoseSampler,
    PredictionToGroundTruthSampler,
)
from .transform import ImageResizeTransform
from .utils import get_category_to_class_mapping, get_class_to_mesh_name_mapping
from .video.frame_selector import (
    FirstKFramesSelector,
    FrameSelectionStrategy,
    LastKFramesSelector,
    RandomKFramesSelector,
)
from .video.video_keyframe_dataset import VideoKeyframeDataset, video_list_from_file

__all__ = ["build_detection_train_loader", "build_detection_test_loader"]

Instance = Dict[str, Any]
InstancePredicate = Callable[[Instance], bool]

logger = logging.getLogger(__name__)


def _compute_num_images_per_worker(cfg: CfgNode) -> int:
    num_workers = get_world_size()
    images_per_batch = cfg.SOLVER.IMS_PER_BATCH
    assert (
        images_per_batch % num_workers == 0
    ), "SOLVER.IMS_PER_BATCH ({}) must be divisible by the number of workers ({}).".format(
        images_per_batch, num_workers
    )
    assert (
        images_per_batch >= num_workers
    ), "SOLVER.IMS_PER_BATCH ({}) must be larger than the number of workers ({}).".format(
        images_per_batch, num_workers
    )
    return images_per_batch // num_workers


@dataclass
class _DatasetCategory:
    # id and name are those of the dataset's annotations file; mapped_id and mapped_name
    # are the category after DATASETS.CATEGORY_MAPS is applied.
    id: int
    name: str
    mapped_id: int
    mapped_name: str
    dataset_name: str


_MergedCategoriesT = Dict[int, List[_DatasetCategory]]


def _get_keep_instance_predicate(cfg: CfgNode, is_train: bool) -> Optional[InstancePredicate]:
    """
    Keeps images that have a non-crowd annotation (DATALOADER.FILTER_EMPTY_ANNOTATIONS) and,
    in training, annotations for at least one of the enabled keypoint, mask and DensePose tasks.
    """
    task_predicates = []
    if is_train:
        min_num_keypoints = cfg.MODEL.ROI_KEYPOINT_HEAD.MIN_KEYPOINTS_PER_IMAGE
        if cfg.MODEL.KEYPOINT_ON and min_num_keypoints > 0:
            task_predicates.append(
                lambda instance: sum(
                    (np.array(ann["keypoints"][2::3]) > 0).sum()
                    for ann in instance["annotations"]
                    if "keypoints" in ann
                )
                >= min_num_keypoints
            )
        if cfg.MODEL.MASK_ON:
            task_predicates.append(
                lambda instance: any("segmentation" in ann for ann in instance["annotations"])
            )
        if cfg.MODEL.DENSEPOSE_ON:
            use_masks = cfg.MODEL.ROI_DENSEPOSE_HEAD.COARSE_SEGM_TRAINED_BY_MASKS
            task_predicates.append(
                lambda instance: any(
                    all(key in ann for key in DENSEPOSE_IUV_KEYS_WITHOUT_MASK)
                    or all(key in ann for key in DENSEPOSE_CSE_KEYS_WITHOUT_MASK)
                    or (use_masks and "segmentation" in ann)
                    for ann in instance["annotations"]
                )
            )
    filter_empty = cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS
    if not filter_empty and not task_predicates:
        return None

    def keep(instance: Instance) -> bool:
        if filter_empty and not (
            "annotations" in instance
            and any(ann.get("is_crowd", 0) == 0 for ann in instance["annotations"])
        ):
            return False
        return not task_predicates or any(p(instance) for p in task_predicates)

    return keep


def _add_category_metadata(cfg: CfgNode, dataset_names: Collection[str]) -> None:
    for dataset_name, whitelisted_cat_ids in cfg.DATASETS.WHITELISTED_CATEGORIES.items():
        meta = MetadataCatalog.get(dataset_name)
        meta.whitelisted_categories = whitelisted_cat_ids
        logger.info(
            "Whitelisted categories for dataset {}: {}".format(
                dataset_name, meta.whitelisted_categories
            )
        )
    for dataset_name, category_map in cfg.DATASETS.CATEGORY_MAPS.items():
        meta = MetadataCatalog.get(dataset_name)
        meta.category_map = {int(src): int(dst) for src, dst in category_map.items()}
        logger.info("Category maps for dataset {}: {}".format(dataset_name, meta.category_map))
    for dataset_name in dataset_names:
        meta = MetadataCatalog.get(dataset_name)
        if not hasattr(meta, "class_to_mesh_name"):
            meta.class_to_mesh_name = get_class_to_mesh_name_mapping(cfg)


def _merge_categories(dataset_names: Collection[str]) -> _MergedCategoriesT:
    merged_categories = defaultdict(list)
    category_names = {}
    for dataset_name in dataset_names:
        meta = MetadataCatalog.get(dataset_name)
        category_map = meta.get("category_map", {})
        cat_ids = meta.get("whitelisted_categories")
        if cat_ids is None:
            cat_ids = meta.categories.keys()
        for cat_id in cat_ids:
            cat_name = meta.categories[cat_id]
            cat_id_mapped = category_map.get(cat_id, cat_id)
            category_names[cat_id] = (
                cat_name
                if cat_id_mapped == cat_id or cat_id_mapped in cat_ids
                else str(cat_id_mapped)
            )
            merged_categories[cat_id_mapped].append(
                _DatasetCategory(
                    id=cat_id,
                    name=cat_name,
                    mapped_id=cat_id_mapped,
                    mapped_name=meta.categories[cat_id_mapped],
                    dataset_name=dataset_name,
                )
            )
    # The name of a mapped category can come from another dataset, so it is set last.
    for cat_id, categories in merged_categories.items():
        if cat_id in category_names:
            for cat in categories:
                cat.mapped_name = category_names[cat_id]
    return merged_categories


def _warn_if_merged_different_categories(merged_categories: _MergedCategoriesT) -> None:
    for cat_id, categories in merged_categories.items():
        if any(cat.name != categories[0].name for cat in categories[1:]):
            cat_summary_str = ", ".join(
                [f"{cat.id} ({cat.name}) from {cat.dataset_name}" for cat in categories]
            )
            logger.warning(
                f"Merged category {cat_id} corresponds to the following categories: "
                f"{cat_summary_str}"
            )


def _add_category_id_to_contiguous_id_maps_to_metadata(
    merged_categories: _MergedCategoriesT,
) -> None:
    per_dataset = defaultdict(list)
    for contiguous_cat_id, cat_id in enumerate(sorted(merged_categories)):
        for cat in merged_categories[cat_id]:
            per_dataset[cat.dataset_name].append((cat_id, contiguous_cat_id, cat))

    for dataset_name, categories in per_dataset.items():
        meta = MetadataCatalog.get(dataset_name)
        if not hasattr(meta, "thing_classes"):
            meta.thing_classes = []
            meta.thing_dataset_id_to_contiguous_id = {}
            meta.thing_dataset_id_to_merged_id = {}
        else:
            meta.thing_classes.clear()
            meta.thing_dataset_id_to_contiguous_id.clear()
            meta.thing_dataset_id_to_merged_id.clear()
        logger.info(f"Dataset {dataset_name}: category ID to contiguous ID mapping:")
        last_cat_id = None
        for cat_id, contiguous_cat_id, cat in categories:
            if cat_id != last_cat_id:
                meta.thing_classes.append(cat.mapped_name)
                last_cat_id = cat_id
            meta.thing_dataset_id_to_contiguous_id[cat.id] = contiguous_cat_id
            meta.thing_dataset_id_to_merged_id[cat.id] = cat.mapped_id
            logger.info(f"{cat.id} ({cat.name}) -> {contiguous_cat_id}")


def _maybe_filter_and_map_categories(
    dataset_name: str, dataset_dicts: List[Instance]
) -> List[Instance]:
    category_id_map = MetadataCatalog.get(dataset_name).thing_dataset_id_to_contiguous_id
    for dataset_dict in dataset_dicts:
        anns = [ann for ann in dataset_dict["annotations"] if ann["category_id"] in category_id_map]
        for ann in anns:
            ann["category_id"] = category_id_map[ann["category_id"]]
        dataset_dict["annotations"] = anns
    return list(dataset_dicts)


def combine_detection_dataset_dicts(
    dataset_names: Collection[str],
    keep_instance_predicate: Optional[InstancePredicate] = None,
    proposal_files: Optional[Collection[str]] = None,
) -> List[Instance]:
    """
    Loads the datasets, merges their categories into one contiguous id space and returns the
    dicts that `keep_instance_predicate` accepts. `proposal_files` match `dataset_names`.
    """
    assert len(dataset_names)
    if proposal_files is None:
        proposal_files = [None] * len(dataset_names)
    assert len(dataset_names) == len(proposal_files)
    dataset_name_to_dicts = {name: DatasetCatalog.get(name) for name in dataset_names}
    merged_categories = _merge_categories(dataset_names)
    _warn_if_merged_different_categories(merged_categories)
    merged_category_names = [
        merged_categories[cat_id][0].mapped_name for cat_id in sorted(merged_categories)
    ]
    _add_category_id_to_contiguous_id_maps_to_metadata(merged_categories)
    for dataset_name, proposal_file in zip(dataset_names, proposal_files):
        dataset_dicts = dataset_name_to_dicts[dataset_name]
        assert len(dataset_dicts), f"Dataset '{dataset_name}' is empty!"
        if proposal_file is not None:
            dataset_dicts = load_proposals_into_dataset(dataset_dicts, proposal_file)
        dataset_dicts = _maybe_filter_and_map_categories(dataset_name, dataset_dicts)
        print_instances_class_histogram(dataset_dicts, merged_category_names)
        dataset_name_to_dicts[dataset_name] = dataset_dicts

    return [
        d
        for d in itertools.chain.from_iterable(dataset_name_to_dicts.values())
        if keep_instance_predicate is None or keep_instance_predicate(d)
    ]


def build_detection_train_loader(cfg: CfgNode, mapper=None):
    """
    Like detectron2's builder, but the datasets of DATASETS.TRAIN may have different,
    compatible category sets. `mapper` defaults to `DatasetMapper(cfg, True)`.
    Returns an infinite iterator of training batches.
    """
    _add_category_metadata(cfg, cfg.DATASETS.TRAIN)
    dataset_dicts = combine_detection_dataset_dicts(
        cfg.DATASETS.TRAIN,
        keep_instance_predicate=_get_keep_instance_predicate(cfg, True),
        proposal_files=cfg.DATASETS.PROPOSAL_FILES_TRAIN if cfg.MODEL.LOAD_PROPOSALS else None,
    )
    if mapper is None:
        mapper = DatasetMapper(cfg, True)
    return d2_build_detection_train_loader(cfg, dataset=dataset_dicts, mapper=mapper)


def build_detection_test_loader(cfg, dataset_name, mapper=None):
    _add_category_metadata(cfg, [dataset_name])
    dataset_dicts = combine_detection_dataset_dicts(
        [dataset_name],
        keep_instance_predicate=_get_keep_instance_predicate(cfg, False),
        proposal_files=(
            [cfg.DATASETS.PROPOSAL_FILES_TEST[list(cfg.DATASETS.TEST).index(dataset_name)]]
            if cfg.MODEL.LOAD_PROPOSALS
            else None
        ),
    )
    sampler = None
    if not cfg.DENSEPOSE_EVALUATION.DISTRIBUTED_INFERENCE:
        sampler = torch.utils.data.SequentialSampler(dataset_dicts)
    if mapper is None:
        mapper = DatasetMapper(cfg, False)
    return d2_build_detection_test_loader(
        dataset_dicts, mapper=mapper, num_workers=cfg.DATALOADER.NUM_WORKERS, sampler=sampler
    )


_FRAME_SELECTORS = {
    FrameSelectionStrategy.RANDOM_K: RandomKFramesSelector,
    FrameSelectionStrategy.FIRST_K: FirstKFramesSelector,
    FrameSelectionStrategy.LAST_K: LastKFramesSelector,
}


def build_frame_selector(cfg: CfgNode):
    """Returns None for the strategy that selects all frames."""
    strategy = FrameSelectionStrategy(cfg.STRATEGY)
    if strategy == FrameSelectionStrategy.ALL:
        return None
    return _FRAME_SELECTORS[strategy](cfg.NUM_IMAGES)


def build_transform(cfg: CfgNode, data_type: str):
    if cfg.TYPE == "resize" and data_type == "image":
        return ImageResizeTransform(cfg.MIN_SIZE, cfg.MAX_SIZE)
    raise ValueError(f"Unknown transform {cfg.TYPE} for data type {data_type}")


def build_combined_loader(cfg: CfgNode, loaders: Collection[Loader], ratios: Sequence[float]):
    return CombinedDataLoader(loaders, _compute_num_images_per_worker(cfg), ratios)


def build_bootstrap_dataset(dataset_name: str, cfg: CfgNode) -> Sequence[torch.Tensor]:
    """
    Dataset of float32 image batches [N, C, H, W] to bootstrap on, built from the metadata of
    `dataset_name` and the bootstrapping image loader config; None if it cannot be created.
    """
    meta = MetadataCatalog.get(dataset_name)
    meta.category_to_class_mapping = get_category_to_class_mapping(cfg)
    meta.categories = cfg.CATEGORIES
    meta.max_count_per_category = cfg.MAX_COUNT_PER_CATEGORY
    logger.info(
        "Category to class mapping for dataset {}: {}".format(
            dataset_name, meta.category_to_class_mapping
        )
    )
    factory = BootstrapDatasetFactoryCatalog.get(meta.dataset_type)
    dataset = None
    if factory is not None:
        dataset = factory(meta, cfg)
    if dataset is None:
        logger.warning(f"Failed to create dataset {dataset_name} of type {meta.dataset_type}")
    return dataset


# sampler type -> (samples CSE, confidence channel to sample by or None to sample uniformly)
_DATA_SAMPLER_TYPES = {
    "densepose_uniform": (False, None),
    "densepose_UV_confidence": (False, "sigma_2"),
    "densepose_fine_segm_confidence": (False, "fine_segm_confidence"),
    "densepose_coarse_segm_confidence": (False, "coarse_segm_confidence"),
    "densepose_cse_uniform": (True, None),
    "densepose_cse_coarse_segm_confidence": (True, "coarse_segm_confidence"),
}


def build_data_sampler(cfg: CfgNode, sampler_cfg: CfgNode, embedder: Optional[torch.nn.Module]):
    if sampler_cfg.TYPE not in _DATA_SAMPLER_TYPES:
        raise ValueError(f"Unknown data sampler type {sampler_cfg.TYPE}")
    is_cse, channel = _DATA_SAMPLER_TYPES[sampler_cfg.TYPE]
    kwargs = {"count_per_class": sampler_cfg.COUNT_PER_CLASS}
    if channel is not None:
        kwargs.update(confidence_channel=channel, search_proportion=0.5)
    if is_cse:
        assert embedder is not None
        kwargs.update(
            cfg=cfg, use_gt_categories=sampler_cfg.USE_GROUND_TRUTH_CATEGORIES, embedder=embedder
        )
        sampler_class = (
            DensePoseCSEUniformSampler if channel is None else DensePoseCSEConfidenceBasedSampler
        )
    else:
        sampler_class = DensePoseUniformSampler if channel is None else DensePoseConfidenceBasedSampler
    data_sampler = PredictionToGroundTruthSampler()
    data_sampler.register_sampler("pred_densepose", "gt_densepose", sampler_class(**kwargs))
    data_sampler.register_sampler("pred_densepose", "gt_masks", MaskFromDensePoseSampler())
    return data_sampler


def build_data_filter(cfg: CfgNode):
    if cfg.TYPE == "detection_score":
        return ScoreBasedFilter(min_score=cfg.MIN_VALUE)
    raise ValueError(f"Unknown data filter type {cfg.TYPE}")


def build_inference_based_loader(
    cfg: CfgNode,
    dataset_cfg: CfgNode,
    model: torch.nn.Module,
    embedder: Optional[torch.nn.Module] = None,
) -> InferenceBasedLoader:
    dataset = build_bootstrap_dataset(dataset_cfg.DATASET, dataset_cfg.IMAGE_LOADER)
    meta = MetadataCatalog.get(dataset_cfg.DATASET)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=dataset_cfg.IMAGE_LOADER.BATCH_SIZE,
        sampler=TrainingSampler(len(dataset)),
        num_workers=dataset_cfg.IMAGE_LOADER.NUM_WORKERS,
        collate_fn=trivial_batch_collator,
        worker_init_fn=worker_init_reset_seed,
    )
    return InferenceBasedLoader(
        model,
        data_loader=data_loader,
        data_sampler=build_data_sampler(cfg, dataset_cfg.DATA_SAMPLER, embedder),
        data_filter=build_data_filter(dataset_cfg.FILTER),
        shuffle=True,
        batch_size=dataset_cfg.INFERENCE.OUTPUT_BATCH_SIZE,
        inference_batch_size=dataset_cfg.INFERENCE.INPUT_BATCH_SIZE,
        category_to_class_mapping=meta.category_to_class_mapping,
    )


def has_inference_based_loaders(cfg: CfgNode) -> bool:
    return len(cfg.BOOTSTRAP_DATASETS) > 0


def build_inference_based_loaders(
    cfg: CfgNode, model: torch.nn.Module
) -> Tuple[List[InferenceBasedLoader], List[float]]:
    loaders = []
    ratios = []
    embedder = build_densepose_embedder(cfg).to(device=model.device)
    for dataset_spec in cfg.BOOTSTRAP_DATASETS:
        dataset_cfg = get_bootstrap_dataset_config().clone()
        dataset_cfg.merge_from_other_cfg(CfgNode(dataset_spec))
        loaders.append(build_inference_based_loader(cfg, dataset_cfg, model, embedder))
        ratios.append(dataset_cfg.RATIO)
    return loaders, ratios


def build_video_list_dataset(meta: Metadata, cfg: CfgNode):
    video_list_fpath = meta.video_list_fpath
    video_base_path = meta.video_base_path
    category = meta.category
    if cfg.TYPE == "video_keyframe":
        frame_selector = build_frame_selector(cfg.SELECT)
        transform = build_transform(cfg.TRANSFORM, data_type="image")
        video_list = video_list_from_file(video_list_fpath, video_base_path)
        keyframe_helper_fpath = getattr(cfg, "KEYFRAME_HELPER", None)
        return VideoKeyframeDataset(
            video_list, category, frame_selector, transform, keyframe_helper_fpath
        )


class _BootstrapDatasetFactoryCatalog(UserDict):
    """Maps a DatasetType to a factory `(Metadata, CfgNode) -> Dataset` of bootstrap datasets."""

    def register(self, dataset_type: DatasetType, factory: Callable[[Metadata, CfgNode], Dataset]):
        assert dataset_type not in self, "Dataset '{}' is already registered!".format(dataset_type)
        self[dataset_type] = factory


BootstrapDatasetFactoryCatalog = _BootstrapDatasetFactoryCatalog()
BootstrapDatasetFactoryCatalog.register(DatasetType.VIDEO_LIST, build_video_list_dataset)
