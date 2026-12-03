import logging
import os
from typing import Optional
from fvcore.common.timer import Timer

from detectron2.data.catalog import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets.lvis import get_lvis_instances_meta
from detectron2.utils.file_io import PathManager

from ..utils import maybe_prepend_base_path
from .coco import (
    DENSEPOSE_METADATA_URL_PREFIX,
    CocoDatasetInfo,
    _dataset_infos,
    _maybe_add_bbox,
    _maybe_add_segm_keypoints_densepose,
    _verify_annotations_have_unique_ids,
    get_metadata,
)

# Rows: name, images root (a prefix of the split folder), annotations file
DATASETS = _dataset_infos(
    """
densepose_lvis_v1_ds1_train_v1 coco_ lvis/densepose_lvis_v1_ds1_train_v1.json
densepose_lvis_v1_ds1_val_v1 coco_ lvis/densepose_lvis_v1_ds1_val_v1.json
densepose_lvis_v1_ds2_train_v1 coco_ lvis/densepose_lvis_v1_ds2_train_v1.json
densepose_lvis_v1_ds2_val_v1 coco_ lvis/densepose_lvis_v1_ds2_val_v1.json
densepose_lvis_v1_ds1_val_animals_100 coco_ lvis/densepose_lvis_v1_val_animals_100_v2.json
"""
)


def _load_lvis_annotations(json_file):
    from lvis import LVIS

    json_file = PathManager.get_local_path(json_file)
    timer = Timer()
    lvis_api = LVIS(json_file)
    if timer.seconds() > 1:
        logging.getLogger(__name__).info(
            "Loading {} takes {:.2f} seconds.".format(json_file, timer.seconds())
        )
    return lvis_api


def _combine_images_with_annotations(dataset_name, image_root, img_datas, ann_datas):
    dataset_dicts = []
    for img_dict, ann_dicts in zip(img_datas, ann_datas):
        # The split folder ("train2017", ...) is the one that the image's coco_url names.
        split_folder, file_name = img_dict["coco_url"].split("/")[-2:]
        objs = []
        for ann_dict in ann_dicts:
            assert ann_dict["image_id"] == img_dict["id"]
            obj = {}
            _maybe_add_bbox(obj, ann_dict)
            obj["iscrowd"] = ann_dict.get("iscrowd", 0)
            obj["category_id"] = ann_dict["category_id"]
            _maybe_add_segm_keypoints_densepose(obj, ann_dict)
            objs.append(obj)
        dataset_dicts.append(
            {
                "file_name": os.path.join(image_root + split_folder, file_name),
                "height": img_dict["height"],
                "width": img_dict["width"],
                "not_exhaustive_category_ids": img_dict.get("not_exhaustive_category_ids", []),
                "neg_category_ids": img_dict.get("neg_category_ids", []),
                "image_id": img_dict["id"],
                "dataset": dataset_name,
                "annotations": objs,
            }
        )
    return dataset_dicts


def load_lvis_json(annotations_json_file: str, image_root: str, dataset_name: str):
    """Leaves the category ids as they are, like load_coco_json of this package."""
    logger = logging.getLogger(__name__)
    lvis_api = _load_lvis_annotations(PathManager.get_local_path(annotations_json_file))

    categories = get_lvis_instances_meta(dataset_name)["thing_classes"]
    MetadataCatalog.get(dataset_name).categories = {
        i + 1: name for i, name in enumerate(categories)
    }
    logger.info(f"Dataset {dataset_name} has {len(categories)} categories")

    img_ids = sorted(lvis_api.imgs.keys())
    imgs = lvis_api.load_imgs(img_ids)
    logger.info("Loaded {} images in LVIS format from {}".format(len(imgs), annotations_json_file))
    anns = [lvis_api.img_ann_map[img_id] for img_id in img_ids]

    _verify_annotations_have_unique_ids(annotations_json_file, anns)
    return _combine_images_with_annotations(dataset_name, image_root, imgs, anns)


def register_dataset(dataset_data: CocoDatasetInfo, datasets_root: Optional[str] = None) -> None:
    annotations_fpath = maybe_prepend_base_path(datasets_root, dataset_data.annotations_fpath)
    images_root = maybe_prepend_base_path(datasets_root, dataset_data.images_root)

    def load_annotations():
        return load_lvis_json(
            annotations_json_file=annotations_fpath,
            image_root=images_root,
            dataset_name=dataset_data.name,
        )

    DatasetCatalog.register(dataset_data.name, load_annotations)
    MetadataCatalog.get(dataset_data.name).set(
        json_file=annotations_fpath,
        image_root=images_root,
        evaluator_type="lvis",
        **get_metadata(DENSEPOSE_METADATA_URL_PREFIX),
    )


def register_datasets(datasets_data, datasets_root: Optional[str] = None) -> None:
    for dataset_data in datasets_data:
        register_dataset(dataset_data, datasets_root)
