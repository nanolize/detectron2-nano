import functools
import json
import logging
import multiprocessing as mp
import numpy as np
import os
from itertools import chain
import pycocotools.mask as mask_util
from PIL import Image

from detectron2.structures.boxes import BoxMode
from detectron2.utils.comm import get_world_size
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import setup_logger

try:
    import cv2  # noqa
except ImportError:
    # OpenCV is optional
    pass


logger = logging.getLogger(__name__)


def _get_cityscapes_files(image_dir, gt_dir):
    """(image, instance id PNG, label id PNG, polygon json) paths of every image of every city."""
    files = []
    cities = PathManager.ls(image_dir)
    logger.info(f"{len(cities)} cities found in '{image_dir}'.")
    suffix = "leftImg8bit.png"
    for city in cities:
        city_img_dir = os.path.join(image_dir, city)
        for basename in PathManager.ls(city_img_dir):
            assert basename.endswith(suffix), basename
            gt_prefix = os.path.join(gt_dir, city, basename[: -len(suffix)] + "gtFine_")
            files.append(
                (
                    os.path.join(city_img_dir, basename),
                    gt_prefix + "instanceIds.png",
                    gt_prefix + "labelIds.png",
                    gt_prefix + "polygons.json",
                )
            )
    assert len(files), "No images found in {}".format(image_dir)
    for f in files[0]:
        assert PathManager.isfile(f), f
    return files


def load_cityscapes_instances(image_dir, gt_dir, from_json=True, to_polygons=True):
    """
    Reads the polygon json files or else the instance id PNGs; segmentations are polygons
    or else RLE masks.
    """
    if from_json:
        assert to_polygons, (
            "Cityscapes's json annotations are in polygon format. "
            "Converting to mask format is not supported now."
        )
    files = _get_cityscapes_files(image_dir, gt_dir)

    logger.info("Preprocessing cityscapes annotations ...")
    pool = mp.Pool(processes=max(mp.cpu_count() // get_world_size() // 2, 4))
    ret = pool.map(
        functools.partial(_cityscapes_files_to_dict, from_json=from_json, to_polygons=to_polygons),
        files,
    )
    logger.info("Loaded {} images from {}".format(len(ret), image_dir))

    from deeplearning.projects.cityscapesApi.cityscapesscripts.helpers.labels import labels

    labels = [l for l in labels if l.hasInstances and not l.ignoreInEval]
    contiguous_ids = {l.id: idx for idx, l in enumerate(labels)}
    for dict_per_image in ret:
        for anno in dict_per_image["annotations"]:
            anno["category_id"] = contiguous_ids[anno["category_id"]]
    return ret


def load_cityscapes_semantic(image_dir, gt_dir):
    ret = []
    gt_dir = PathManager.get_local_path(gt_dir)
    for image_file, _, label_file, json_file in _get_cityscapes_files(image_dir, gt_dir):
        with PathManager.open(json_file, "r") as f:
            jsonobj = json.load(f)
        ret.append(
            {
                "file_name": image_file,
                "sem_seg_file_name": label_file.replace("labelIds", "labelTrainIds"),
                "height": jsonobj["imgHeight"],
                "width": jsonobj["imgWidth"],
            }
        )
    assert len(ret), f"No images found in {image_dir}!"
    assert PathManager.isfile(
        ret[0]["sem_seg_file_name"]
    ), "Please generate labelTrainIds.png with cityscapesscripts/preparation/createTrainIdLabelImgs.py"  # noqa
    return ret


def _annotations_from_json(jsonobj):
    from deeplearning.projects.cityscapesApi.cityscapesscripts.helpers.labels import name2label
    from shapely.geometry import MultiPolygon, Polygon

    annos = []
    # cityscapesScripts draws the polygons in order, later ones over earlier ones. Going
    # backwards and cutting what is already covered resolves overlaps the same way.
    covered = Polygon()
    for obj in jsonobj["objects"][::-1]:
        if "deleted" in obj:
            continue
        label_name = obj["label"]
        is_group = label_name.endswith("group")
        try:
            label = name2label[label_name]
        except KeyError:
            if not is_group:
                raise
            label = name2label[label_name[: -len("group")]]
        if label.id < 0:
            continue

        # Raw coordinates are integer pixel indices, hence +0.5. cityscapesScripts rasterizes
        # with PIL, which fills every pixel whose center is inside and so draws polygons
        # about 0.5 fatter: dilate by that much.
        poly = Polygon(np.asarray(obj["polygon"], dtype="f4") + 0.5).buffer(0.5, resolution=4)

        if not label.hasInstances or label.ignoreInEval:
            covered = covered.union(poly)
            continue

        visible = poly.difference(covered)
        if visible.is_empty:
            continue
        covered = covered.union(poly)

        if isinstance(visible, Polygon):
            parts = [visible]
        elif isinstance(visible, MultiPolygon):
            parts = visible.geoms
        else:
            raise NotImplementedError("Unknown geometric structure {}".format(visible))

        annos.append(
            {
                "iscrowd": is_group,
                "category_id": label.id,
                # Exterior boundaries only: holes are not supported downstream.
                "segmentation": [list(chain(*part.exterior.coords)) for part in parts],
                "bbox": visible.bounds,
                "bbox_mode": BoxMode.XYXY_ABS,
            }
        )
    return annos


def _annotations_from_instance_ids(inst_image, to_polygons):
    from deeplearning.projects.cityscapesApi.cityscapesscripts.helpers.labels import id2label

    annos = []
    # Ids below 24 are stuff labels.
    for instance_id in np.unique(inst_image[inst_image >= 24]):
        # Ids below 1000 are crowd regions and equal the label id; others are label * 1000 + n.
        label = id2label[instance_id // 1000 if instance_id >= 1000 else instance_id]
        if not label.hasInstances or label.ignoreInEval:
            continue

        mask = np.asarray(inst_image == instance_id, dtype=np.uint8, order="F")
        ys, xs = np.nonzero(mask)
        xmin, ymin, xmax, ymax = xs.min(), ys.min(), xs.max(), ys.max()
        if xmax <= xmin or ymax <= ymin:
            continue
        if to_polygons:
            contours = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
            segmentation = [c.reshape(-1).tolist() for c in contours if len(c) >= 3]
            if len(segmentation) == 0:
                continue
        else:
            segmentation = mask_util.encode(mask[:, :, None])[0]
        annos.append(
            {
                "iscrowd": instance_id < 1000,
                "category_id": label.id,
                "bbox": (xmin, ymin, xmax, ymax),
                "bbox_mode": BoxMode.XYXY_ABS,
                "segmentation": segmentation,
            }
        )
    return annos


def _cityscapes_files_to_dict(files, from_json, to_polygons):
    """Category ids are cityscapes label ids here. `files`: an item of _get_cityscapes_files."""
    image_file, instance_id_file, _, json_file = files

    if from_json:
        with PathManager.open(json_file, "r") as f:
            jsonobj = json.load(f)
        height, width = jsonobj["imgHeight"], jsonobj["imgWidth"]
        annos = _annotations_from_json(jsonobj)
    else:
        with PathManager.open(instance_id_file, "rb") as f:
            inst_image = np.asarray(Image.open(f), order="F")
        height, width = inst_image.shape[:2]
        annos = _annotations_from_instance_ids(inst_image, to_polygons)
    return {
        "file_name": image_file,
        "image_id": os.path.basename(image_file),
        "height": height,
        "width": width,
        "annotations": annos,
    }


def main() -> None:
    """
    Usage: python -m detectron2.data.datasets.cityscapes \
        cityscapes/leftImg8bit/train cityscapes/gtFine/train
    """
    global logger
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("image_dir")
    parser.add_argument("gt_dir")
    parser.add_argument("--type", choices=["instance", "semantic"], default="instance")
    args = parser.parse_args()
    from deeplearning.projects.cityscapesApi.cityscapesscripts.helpers.labels import labels
    from detectron2.data.catalog import Metadata

    from .coco import _save_visualizations

    logger = setup_logger(name=__name__)

    if args.type == "instance":
        dicts = load_cityscapes_instances(
            args.image_dir, args.gt_dir, from_json=True, to_polygons=True
        )
        meta = Metadata().set(
            thing_classes=[k.name for k in labels if k.hasInstances and not k.ignoreInEval]
        )
    else:
        dicts = load_cityscapes_semantic(args.image_dir, args.gt_dir)
        stuff = [k for k in labels if k.trainId != 255]
        meta = Metadata().set(
            stuff_classes=[k.name for k in stuff], stuff_colors=[k.color for k in stuff]
        )
    logger.info("Done loading {} samples.".format(len(dicts)))
    _save_visualizations(dicts, meta, "cityscapes-data-vis")


if __name__ == "__main__":
    main()
