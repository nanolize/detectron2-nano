import json
import logging
import os

from detectron2.data.catalog import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager

from .builtin_meta import CITYSCAPES_CATEGORIES

logger = logging.getLogger(__name__)


def get_cityscapes_panoptic_files(image_dir, gt_dir, json_info):
    cities = PathManager.ls(image_dir)
    logger.info(f"{len(cities)} cities found in '{image_dir}'.")
    suffix = "_leftImg8bit.png"
    image_dict = {}
    for city in cities:
        city_img_dir = os.path.join(image_dir, city)
        for basename in PathManager.ls(city_img_dir):
            assert basename.endswith(suffix), basename
            image_id = os.path.basename(basename)[: -len(suffix)]
            image_dict[image_id] = os.path.join(city_img_dir, basename)

    files = []
    for ann in json_info["annotations"]:
        image_file = image_dict.get(ann["image_id"], None)
        assert image_file is not None, "No image {} found for annotation {}".format(
            ann["image_id"], ann["file_name"]
        )
        files.append((image_file, os.path.join(gt_dir, ann["file_name"]), ann["segments_info"]))

    assert len(files), "No images found in {}".format(image_dir)
    assert PathManager.isfile(files[0][0]), files[0][0]
    assert PathManager.isfile(files[0][1]), files[0][1]
    return files


def load_cityscapes_panoptic(image_dir, gt_dir, gt_json, meta):
    """`meta` has "thing_dataset_id_to_contiguous_id" and "stuff_dataset_id_to_contiguous_id"."""
    assert os.path.exists(
        gt_json
    ), "Please run `python cityscapesscripts/preparation/createPanopticImgs.py` to generate label files."  # noqa
    with open(gt_json) as f:
        json_info = json.load(f)

    ret = []
    for image_file, label_file, segments_info in get_cityscapes_panoptic_files(
        image_dir, gt_dir, json_info
    ):
        for segment in segments_info:
            category_id = segment["category_id"]
            kind = "thing" if category_id in meta["thing_dataset_id_to_contiguous_id"] else "stuff"
            segment["category_id"] = meta[kind + "_dataset_id_to_contiguous_id"][category_id]
        ret.append(
            {
                "file_name": image_file,
                "image_id": "_".join(
                    os.path.splitext(os.path.basename(image_file))[0].split("_")[:3]
                ),
                "sem_seg_file_name": image_file.replace("leftImg8bit", "gtFine").split(".")[0]
                + "_labelTrainIds.png",
                "pan_seg_file_name": label_file,
                "segments_info": segments_info,
            }
        )
    assert len(ret), f"No images found in {image_dir}!"
    assert PathManager.isfile(
        ret[0]["sem_seg_file_name"]
    ), "Please generate labelTrainIds.png with cityscapesscripts/preparation/createTrainIdLabelImgs.py"  # noqa
    assert PathManager.isfile(
        ret[0]["pan_seg_file_name"]
    ), "Please generate panoptic annotation with python cityscapesscripts/preparation/createPanopticImgs.py"  # noqa
    return ret


def register_all_cityscapes_panoptic(root):
    # Things and stuff share one contiguous id space (the trainId) and one list of names and
    # colors. A panoptic id is category_id * 1000 + instance_id.
    meta = {"thing_dataset_id_to_contiguous_id": {}, "stuff_dataset_id_to_contiguous_id": {}}
    for kind in ("thing", "stuff"):
        meta[kind + "_classes"] = [k["name"] for k in CITYSCAPES_CATEGORIES]
        meta[kind + "_colors"] = [k["color"] for k in CITYSCAPES_CATEGORIES]
    for k in CITYSCAPES_CATEGORIES:
        kind = "thing" if k["isthing"] == 1 else "stuff"
        meta[kind + "_dataset_id_to_contiguous_id"][k["id"]] = k["trainId"]

    for split in ("train", "val"):
        image_dir = os.path.join(root, "cityscapes/leftImg8bit", split)
        gt_dir = os.path.join(root, "cityscapes/gtFine/cityscapes_panoptic_" + split)
        gt_json = gt_dir + ".json"
        key = "cityscapes_fine_panoptic_" + split

        DatasetCatalog.register(
            key, lambda x=image_dir, y=gt_dir, z=gt_json: load_cityscapes_panoptic(x, y, z, meta)
        )
        MetadataCatalog.get(key).set(
            panoptic_root=gt_dir,
            image_root=image_dir,
            panoptic_json=gt_json,
            gt_dir=gt_dir.replace("cityscapes_panoptic_", ""),
            evaluator_type="cityscapes_panoptic_seg",
            ignore_label=255,
            label_divisor=1000,
            **meta,
        )
