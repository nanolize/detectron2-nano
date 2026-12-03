import logging
import os
from fvcore.common.timer import Timer

from detectron2.data.catalog import DatasetCatalog, MetadataCatalog
from detectron2.structures.boxes import BoxMode
from detectron2.utils.file_io import PathManager

from .builtin_meta import _get_coco_instances_meta
from .lvis_v0_5_categories import LVIS_CATEGORIES as LVIS_V0_5_CATEGORIES
from .lvis_v1_categories import LVIS_CATEGORIES as LVIS_V1_CATEGORIES
from .lvis_v1_category_image_count import LVIS_CATEGORY_IMAGE_COUNT as LVIS_V1_CATEGORY_IMAGE_COUNT

logger = logging.getLogger(__name__)

__all__ = ["load_lvis_json", "register_lvis_instances", "get_lvis_instances_meta"]


def register_lvis_instances(name, metadata, json_file, image_root):
    DatasetCatalog.register(name, lambda: load_lvis_json(json_file, image_root, name))
    MetadataCatalog.get(name).set(
        json_file=json_file, image_root=image_root, evaluator_type="lvis", **metadata
    )


def _file_name(image_root, img_dict):
    """Image path under the split folder ("train2017", ...) that the image's coco_url names."""
    split_folder, file_name = img_dict["coco_url"].split("/")[-2:]
    return os.path.join(image_root + split_folder, file_name)


def load_lvis_json(json_file, image_root, dataset_name=None, extra_annotation_keys=None):
    """With `dataset_name`, also sets the built-in LVIS metadata of that name on the dataset."""
    from lvis import LVIS

    json_file = PathManager.get_local_path(json_file)

    timer = Timer()
    lvis_api = LVIS(json_file)
    if timer.seconds() > 1:
        logger.info("Loading {} takes {:.2f} seconds.".format(json_file, timer.seconds()))

    # Set for datasets that use COCO's category ids; LVIS ids are 1-based and contiguous.
    id_map = None
    if dataset_name is not None:
        meta = get_lvis_instances_meta(dataset_name)
        MetadataCatalog.get(dataset_name).set(**meta)
        id_map = meta.get("thing_dataset_id_to_contiguous_id")

    img_ids = sorted(lvis_api.imgs.keys())
    imgs = lvis_api.load_imgs(img_ids)
    anns = [lvis_api.img_ann_map[img_id] for img_id in img_ids]

    ann_ids = [ann["id"] for anns_per_image in anns for ann in anns_per_image]
    assert len(set(ann_ids)) == len(ann_ids), "Annotation ids in '{}' are not unique".format(
        json_file
    )

    logger.info("Loaded {} images in the LVIS format from {}".format(len(imgs), json_file))

    if extra_annotation_keys:
        logger.info(
            "The following extra annotation keys will be loaded: {} ".format(extra_annotation_keys)
        )
    else:
        extra_annotation_keys = []

    dataset_dicts = []
    for img_dict, img_anns in zip(imgs, anns):
        image_id = img_dict["id"]
        objs = []
        for anno in img_anns:
            assert anno["image_id"] == image_id
            category_id = anno["category_id"]
            segm = anno["segmentation"]
            assert all(
                len(poly) % 2 == 0 and len(poly) >= 6 for poly in segm
            ), "Annotation contains an invalid polygon with < 3 points"
            assert len(segm) > 0
            obj = {
                "bbox": anno["bbox"],
                "bbox_mode": BoxMode.XYWH_ABS,
                "category_id": id_map[category_id] if id_map is not None else category_id - 1,
                "segmentation": segm,
            }
            for key in extra_annotation_keys:
                obj[key] = anno[key]
            objs.append(obj)
        dataset_dicts.append(
            {
                "file_name": _file_name(image_root, img_dict),
                "height": img_dict["height"],
                "width": img_dict["width"],
                "not_exhaustive_category_ids": img_dict.get("not_exhaustive_category_ids", []),
                "neg_category_ids": img_dict.get("neg_category_ids", []),
                "image_id": image_id,
                "annotations": objs,
            }
        )
    return dataset_dicts


def _thing_classes(categories, count):
    assert len(categories) == count
    cat_ids = [k["id"] for k in categories]
    assert min(cat_ids) == 1 and max(cat_ids) == len(
        cat_ids
    ), "Category ids are not in [1, #categories], as expected"
    return [k["synonyms"][0] for k in sorted(categories, key=lambda x: x["id"])]


def get_lvis_instances_meta(dataset_name):
    if "cocofied" in dataset_name:
        return _get_coco_instances_meta()
    if "v0.5" in dataset_name:
        return {"thing_classes": _thing_classes(LVIS_V0_5_CATEGORIES, 1230)}
    if "v1" in dataset_name:
        return {
            "thing_classes": _thing_classes(LVIS_V1_CATEGORIES, 1203),
            "class_image_count": LVIS_V1_CATEGORY_IMAGE_COUNT,
        }
    raise ValueError("No built-in metadata for dataset {}".format(dataset_name))


def main() -> None:
    """Usage: python -m detectron2.data.datasets.lvis json image_root dataset_name vis_limit"""
    global logger
    import sys

    import detectron2.data.datasets  # noqa: F401, registers the builtin metadata
    from detectron2.utils.logger import setup_logger

    from .coco import _save_visualizations

    logger = setup_logger(name=__name__)
    dicts = load_lvis_json(sys.argv[1], sys.argv[2], sys.argv[3])
    logger.info("Done loading {} samples.".format(len(dicts)))
    _save_visualizations(
        dicts[: int(sys.argv[4])], MetadataCatalog.get(sys.argv[3]), "lvis-data-vis"
    )


if __name__ == "__main__":
    main()
