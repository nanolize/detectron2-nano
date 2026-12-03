import contextlib
import datetime
import io
import json
import logging
import numpy as np
import os
import shutil
import pycocotools.mask as mask_util
from fvcore.common.timer import Timer
from iopath.common.file_io import file_lock
from PIL import Image

from detectron2.data.catalog import DatasetCatalog, MetadataCatalog
from detectron2.structures.boxes import Boxes, BoxMode
from detectron2.structures.masks import PolygonMasks
from detectron2.structures.rotated_boxes import RotatedBoxes
from detectron2.utils.file_io import PathManager

logger = logging.getLogger(__name__)

__all__ = [
    "load_coco_json",
    "load_sem_seg",
    "convert_to_coco_json",
    "register_coco_instances",
]


def _valid_polygons(segm):
    return [poly for poly in segm if len(poly) % 2 == 0 and len(poly) >= 6]


def load_coco_json(json_file, image_root, dataset_name=None, extra_annotation_keys=None):
    """
    With `dataset_name`, category ids are mapped to [0, #categories) and that dataset's
    metadata gets "thing_classes" and "thing_dataset_id_to_contiguous_id".
    """
    from pycocotools.coco import COCO

    timer = Timer()
    json_file = PathManager.get_local_path(json_file)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_api = COCO(json_file)
    if timer.seconds() > 1:
        logger.info("Loading {} takes {:.2f} seconds.".format(json_file, timer.seconds()))

    id_map = None
    if dataset_name is not None:
        meta = MetadataCatalog.get(dataset_name)
        cat_ids = sorted(coco_api.getCatIds())
        meta.thing_classes = [c["name"] for c in coco_api.loadCats(cat_ids)]
        if not (min(cat_ids) == 1 and max(cat_ids) == len(cat_ids)) and "coco" not in dataset_name:
            logger.warning(
                "\nCategory ids in annotations are not in [1, #categories]! "
                "We'll apply a mapping for you.\n"
            )
        id_map = {v: i for i, v in enumerate(cat_ids)}
        meta.thing_dataset_id_to_contiguous_id = id_map

    img_ids = sorted(coco_api.imgs.keys())
    imgs = coco_api.loadImgs(img_ids)
    anns = [coco_api.imgToAnns[img_id] for img_id in img_ids]
    num_matched = sum(len(x) for x in anns)
    if num_matched < len(coco_api.anns):
        logger.warning(
            f"{json_file} contains {len(coco_api.anns)} annotations, but only "
            f"{num_matched} of them match to images in the file."
        )

    # The COCO2014 minival and valminusminival files are known to repeat a few ids.
    if "minival" not in json_file:
        ann_ids = [ann["id"] for anns_per_image in anns for ann in anns_per_image]
        assert len(set(ann_ids)) == len(ann_ids), "Annotation ids in '{}' are not unique!".format(
            json_file
        )

    logger.info("Loaded {} images in COCO format from {}".format(len(imgs), json_file))

    ann_keys = ["iscrowd", "bbox", "keypoints", "category_id"] + (extra_annotation_keys or [])
    num_without_segmentation = 0
    dataset_dicts = []
    for img, img_anns in zip(imgs, anns):
        image_id = img["id"]
        objs = []
        for anno in img_anns:
            assert anno["image_id"] == image_id
            assert anno.get("ignore", 0) == 0, '"ignore" in COCO json file is not supported.'

            obj = {key: anno[key] for key in ann_keys if key in anno}
            if "bbox" in obj and len(obj["bbox"]) == 0:
                raise ValueError(
                    f"One annotation of image {image_id} contains empty 'bbox' value! "
                    "This json does not have valid COCO format."
                )

            segm = anno.get("segmentation", None)
            if segm:
                if isinstance(segm, dict):
                    if isinstance(segm["counts"], list):
                        segm = mask_util.frPyObjects(segm, *segm["size"])
                else:
                    segm = _valid_polygons(segm)
                    if len(segm) == 0:
                        num_without_segmentation += 1
                        continue
                obj["segmentation"] = segm

            keypts = anno.get("keypoints", None)
            if keypts:
                # Annotated x, y are integer pixel indices; +0.5 makes them continuous.
                for idx, v in enumerate(keypts):
                    if idx % 3 != 2:
                        keypts[idx] = v + 0.5
                obj["keypoints"] = keypts

            obj["bbox_mode"] = BoxMode.XYWH_ABS
            if id_map:
                category_id = obj["category_id"]
                try:
                    obj["category_id"] = id_map[category_id]
                except KeyError as e:
                    raise KeyError(
                        f"Encountered category_id={category_id} "
                        "but this id does not exist in 'categories' of the json file."
                    ) from e
            objs.append(obj)
        dataset_dicts.append(
            {
                "file_name": os.path.join(image_root, img["file_name"]),
                "height": img["height"],
                "width": img["width"],
                "image_id": image_id,
                "annotations": objs,
            }
        )

    if num_without_segmentation > 0:
        logger.warning(
            "Filtered out {} instances without valid segmentation. ".format(
                num_without_segmentation
            )
            + "There might be issues in your dataset generation process.  Please "
            "check https://detectron2.readthedocs.io/en/latest/tutorials/datasets.html carefully"
        )
    return dataset_dicts


def load_sem_seg(gt_root, image_root, gt_ext="png", image_ext="jpg"):
    """Pairs the files of both directories that have the same path, extensions aside."""

    def list_sorted(root, ext):
        return sorted(
            (os.path.join(root, f) for f in PathManager.ls(root) if f.endswith(ext)),
            key=lambda path: os.path.splitext(os.path.normpath(os.path.relpath(path, root)))[0],
        )

    input_files = list_sorted(image_root, image_ext)
    gt_files = list_sorted(gt_root, gt_ext)
    assert len(gt_files) > 0, "No annotations found in {}.".format(gt_root)

    if len(input_files) != len(gt_files):
        logger.warning(
            "Directory {} and {} has {} and {} files, respectively.".format(
                image_root, gt_root, len(input_files), len(gt_files)
            )
        )
        common = sorted(
            {os.path.basename(f)[: -len(image_ext)] for f in input_files}
            & {os.path.basename(f)[: -len(gt_ext)] for f in gt_files}
        )
        logger.warning("Will use their intersection of {} files.".format(len(common)))
        input_files = [os.path.join(image_root, f + image_ext) for f in common]
        gt_files = [os.path.join(gt_root, f + gt_ext) for f in common]

    logger.info(
        "Loaded {} images with semantic segmentation from {}".format(len(input_files), image_root)
    )
    return [
        {"file_name": img_path, "sem_seg_file_name": gt_path}
        for img_path, gt_path in zip(input_files, gt_files)
    ]


def convert_to_coco_dict(dataset_name):
    """Converts keypoints and RLE counts of the dataset dicts in place."""
    dataset_dicts = DatasetCatalog.get(dataset_name)
    metadata = MetadataCatalog.get(dataset_name)

    if hasattr(metadata, "thing_dataset_id_to_contiguous_id"):
        dataset_ids = {v: k for k, v in metadata.thing_dataset_id_to_contiguous_id.items()}
    else:
        dataset_ids = None

    def dataset_id(contiguous_id):
        return dataset_ids[contiguous_id] if dataset_ids is not None else contiguous_id

    categories = [
        {"id": dataset_id(i), "name": name} for i, name in enumerate(metadata.thing_classes)
    ]

    logger.info("Converting dataset dicts into COCO format")
    coco_images = []
    coco_annotations = []
    for index, image_dict in enumerate(dataset_dicts):
        coco_image = {
            "id": image_dict.get("image_id", index),
            "width": int(image_dict["width"]),
            "height": int(image_dict["height"]),
            "file_name": str(image_dict["file_name"]),
        }
        coco_images.append(coco_image)

        for annotation in image_dict.get("annotations", []):
            bbox = annotation["bbox"]
            if isinstance(bbox, np.ndarray):
                if bbox.ndim != 1:
                    raise ValueError(f"bbox has to be 1-dimensional. Got shape={bbox.shape}.")
                bbox = bbox.tolist()
            if len(bbox) not in [4, 5]:
                raise ValueError(f"bbox has to has length 4 or 5. Got {bbox}.")
            rotated = len(bbox) == 5
            bbox = BoxMode.convert(
                bbox, annotation["bbox_mode"], BoxMode.XYWHA_ABS if rotated else BoxMode.XYWH_ABS
            )

            segmentation = annotation.get("segmentation")
            if "segmentation" in annotation:
                if isinstance(segmentation, list):
                    area = PolygonMasks([segmentation]).area()[0].item()
                elif isinstance(segmentation, dict):
                    area = mask_util.area(segmentation).item()
                else:
                    raise TypeError(f"Unknown segmentation type {type(segmentation)}!")
            elif rotated:
                area = RotatedBoxes([bbox]).area()[0].item()
            else:
                bbox_xyxy = BoxMode.convert(bbox, BoxMode.XYWH_ABS, BoxMode.XYXY_ABS)
                area = Boxes([bbox_xyxy]).area()[0].item()

            coco_annotation = {
                "id": len(coco_annotations) + 1,
                "image_id": coco_image["id"],
                "bbox": [round(float(x), 3) for x in bbox],
                "area": float(area),
                "iscrowd": int(annotation.get("iscrowd", 0)),
                "category_id": int(dataset_id(annotation["category_id"])),
            }

            if "keypoints" in annotation:
                keypoints = annotation["keypoints"]
                # Back to COCO's integer pixel indices, see load_coco_json.
                for idx, v in enumerate(keypoints):
                    if idx % 3 != 2:
                        keypoints[idx] = v - 0.5
                coco_annotation["keypoints"] = keypoints
                if "num_keypoints" in annotation:
                    coco_annotation["num_keypoints"] = annotation["num_keypoints"]
                else:
                    coco_annotation["num_keypoints"] = sum(kp > 0 for kp in keypoints[2::3])

            if "segmentation" in annotation:
                coco_annotation["segmentation"] = segmentation
                if isinstance(segmentation, dict) and not isinstance(segmentation["counts"], str):
                    segmentation["counts"] = segmentation["counts"].decode("ascii")

            coco_annotations.append(coco_annotation)

    logger.info(
        "Conversion finished, "
        f"#images: {len(coco_images)}, #annotations: {len(coco_annotations)}"
    )

    coco_dict = {
        "info": {
            "date_created": str(datetime.datetime.now()),
            "description": "Automatically generated COCO json file for Detectron2.",
        },
        "images": coco_images,
        "categories": categories,
        "licenses": None,
    }
    if len(coco_annotations) > 0:
        coco_dict["annotations"] = coco_annotations
    return coco_dict


def convert_to_coco_json(dataset_name, output_file, allow_cached=True):
    PathManager.mkdirs(os.path.dirname(output_file))
    with file_lock(output_file):
        if PathManager.exists(output_file) and allow_cached:
            logger.warning(
                f"Using previously cached COCO format annotations at '{output_file}'. "
                "You need to clear the cache file if your dataset has been modified."
            )
        else:
            logger.info(f"Converting annotations of dataset '{dataset_name}' to COCO format ...)")
            coco_dict = convert_to_coco_dict(dataset_name)

            logger.info(f"Caching COCO format annotations at '{output_file}' ...")
            tmp_file = output_file + ".tmp"
            with PathManager.open(tmp_file, "w") as f:
                json.dump(coco_dict, f)
            shutil.move(tmp_file, output_file)


def register_coco_instances(name, metadata, json_file, image_root):
    assert isinstance(name, str), name
    assert isinstance(json_file, (str, os.PathLike)), json_file
    assert isinstance(image_root, (str, os.PathLike)), image_root
    if name not in DatasetCatalog:
        DatasetCatalog.register(name, lambda: load_coco_json(json_file, image_root, name))
    MetadataCatalog.get(name).set(
        json_file=json_file, image_root=image_root, evaluator_type="coco", **metadata
    )


def _save_visualizations(dicts, meta, dirname):
    from detectron2.utils.visualizer import Visualizer

    os.makedirs(dirname, exist_ok=True)
    for d in dicts:
        with PathManager.open(d["file_name"], "rb") as f:
            img = np.array(Image.open(f))
        vis = Visualizer(img, metadata=meta).draw_dataset_dict(d)
        vis.save(os.path.join(dirname, os.path.basename(d["file_name"])))


def main() -> None:
    """Usage: python -m detectron2.data.datasets.coco path/to/json path/to/image_root dataset_name"""
    global logger
    import sys

    import detectron2.data.datasets  # noqa: F401, registers the builtin metadata
    from detectron2.utils.logger import setup_logger

    logger = setup_logger(name=__name__)
    assert sys.argv[3] in DatasetCatalog.list()
    dicts = load_coco_json(sys.argv[1], sys.argv[2], sys.argv[3])
    logger.info("Done loading {} samples.".format(len(dicts)))
    _save_visualizations(dicts, MetadataCatalog.get(sys.argv[3]), "coco-data-vis")


if __name__ == "__main__":
    main()
