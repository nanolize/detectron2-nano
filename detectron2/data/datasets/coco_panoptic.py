import copy
import json
import os

from detectron2.data.catalog import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager

from .coco import load_coco_json, load_sem_seg

__all__ = ["register_coco_panoptic", "register_coco_panoptic_separated"]


def load_coco_panoptic_json(json_file, image_dir, gt_dir, meta):
    """`meta` has "thing_dataset_id_to_contiguous_id" and "stuff_dataset_id_to_contiguous_id"."""
    with PathManager.open(json_file) as f:
        json_info = json.load(f)

    ret = []
    for ann in json_info["annotations"]:
        for segment in ann["segments_info"]:
            category_id = segment["category_id"]
            segment["isthing"] = category_id in meta["thing_dataset_id_to_contiguous_id"]
            kind = "thing" if segment["isthing"] else "stuff"
            segment["category_id"] = meta[kind + "_dataset_id_to_contiguous_id"][category_id]
        ret.append(
            {
                "file_name": os.path.join(
                    image_dir, os.path.splitext(ann["file_name"])[0] + ".jpg"
                ),
                "image_id": int(ann["image_id"]),
                "pan_seg_file_name": os.path.join(gt_dir, ann["file_name"]),
                "segments_info": ann["segments_info"],
            }
        )
    assert len(ret), f"No images found in {image_dir}!"
    assert PathManager.isfile(ret[0]["file_name"]), ret[0]["file_name"]
    assert PathManager.isfile(ret[0]["pan_seg_file_name"]), ret[0]["pan_seg_file_name"]
    return ret


def register_coco_panoptic(
    name, metadata, image_root, panoptic_root, panoptic_json, instances_json=None
):
    DatasetCatalog.register(
        name, lambda: load_coco_panoptic_json(panoptic_json, image_root, panoptic_root, metadata)
    )
    MetadataCatalog.get(name).set(
        panoptic_root=panoptic_root,
        image_root=image_root,
        panoptic_json=panoptic_json,
        json_file=instances_json,
        evaluator_type="coco_panoptic_seg",
        ignore_label=255,
        label_divisor=1000,
        **metadata,
    )


def register_coco_panoptic_separated(
    name, metadata, image_root, panoptic_root, panoptic_json, sem_seg_root, instances_json
):
    """
    Registers `name + "_separated"`, whose dicts join the instance annotations of
    `instances_json` with the semantic annotations of `sem_seg_root` (things are 0 there, stuff
    1 and up), and the semantic-only dataset `name + "_stuffonly"`.
    """
    panoptic_name = name + "_separated"
    DatasetCatalog.register(
        panoptic_name,
        lambda: merge_to_panoptic(
            load_coco_json(instances_json, image_root, panoptic_name),
            load_sem_seg(sem_seg_root, image_root),
        ),
    )
    MetadataCatalog.get(panoptic_name).set(
        panoptic_root=panoptic_root,
        image_root=image_root,
        panoptic_json=panoptic_json,
        sem_seg_root=sem_seg_root,
        json_file=instances_json,
        evaluator_type="coco_panoptic_seg",
        ignore_label=255,
        **metadata,
    )

    semantic_name = name + "_stuffonly"
    DatasetCatalog.register(semantic_name, lambda: load_sem_seg(sem_seg_root, image_root))
    MetadataCatalog.get(semantic_name).set(
        sem_seg_root=sem_seg_root,
        image_root=image_root,
        evaluator_type="sem_seg",
        ignore_label=255,
        **metadata,
    )


def merge_to_panoptic(detection_dicts, sem_seg_dicts):
    sem_seg_by_file = {x["file_name"]: x for x in sem_seg_dicts}
    assert len(sem_seg_by_file) > 0

    results = []
    for det_dict in detection_dicts:
        dic = copy.copy(det_dict)
        dic.update(sem_seg_by_file[dic["file_name"]])
        results.append(dic)
    return results


if __name__ == "__main__":
    # Usage: python -m detectron2.data.datasets.coco_panoptic \
    #     path/to/image_root path/to/panoptic_root path/to/panoptic_json dataset_name num_images
    import sys

    import detectron2.data.datasets  # noqa: F401, registers the builtin metadata
    from detectron2.utils.logger import setup_logger

    from .coco import _save_visualizations

    logger = setup_logger(name=__name__)
    assert sys.argv[4] in DatasetCatalog.list()
    meta = MetadataCatalog.get(sys.argv[4])

    dicts = load_coco_panoptic_json(sys.argv[3], sys.argv[1], sys.argv[2], meta.as_dict())
    logger.info("Done loading {} samples.".format(len(dicts)))
    _save_visualizations(dicts[: max(int(sys.argv[5]), 1)], meta, "coco-data-vis")
