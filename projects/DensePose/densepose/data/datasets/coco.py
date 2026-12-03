import contextlib
import io
import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional
from fvcore.common.timer import Timer

from detectron2.data.catalog import DatasetCatalog, MetadataCatalog
from detectron2.structures.boxes import BoxMode
from detectron2.utils.file_io import PathManager

from ..utils import maybe_prepend_base_path

DENSEPOSE_MASK_KEY = "dp_masks"
DENSEPOSE_IUV_KEYS_WITHOUT_MASK = ["dp_x", "dp_y", "dp_I", "dp_U", "dp_V"]
DENSEPOSE_CSE_KEYS_WITHOUT_MASK = ["dp_x", "dp_y", "dp_vertex", "ref_model"]
DENSEPOSE_ALL_POSSIBLE_KEYS = set(
    DENSEPOSE_IUV_KEYS_WITHOUT_MASK + DENSEPOSE_CSE_KEYS_WITHOUT_MASK + [DENSEPOSE_MASK_KEY]
)
DENSEPOSE_METADATA_URL_PREFIX = "https://dl.fbaipublicfiles.com/densepose/data/"


@dataclass
class CocoDatasetInfo:
    name: str
    images_root: str
    annotations_fpath: str


def _dataset_infos(rows):
    return [CocoDatasetInfo(*row.split()) for row in rows.strip().split("\n")]


# Rows: name, images root, annotations file
DATASETS = _dataset_infos(
    """
densepose_coco_2014_train coco/train2014 coco/annotations/densepose_train2014.json
densepose_coco_2014_minival coco/val2014 coco/annotations/densepose_minival2014.json
densepose_coco_2014_minival_100 coco/val2014 coco/annotations/densepose_minival2014_100.json
densepose_coco_2014_valminusminival coco/val2014 coco/annotations/densepose_valminusminival2014.json
densepose_coco_2014_train_cse coco/train2014 coco_cse/densepose_train2014_cse.json
densepose_coco_2014_minival_cse coco/val2014 coco_cse/densepose_minival2014_cse.json
densepose_coco_2014_minival_100_cse coco/val2014 coco_cse/densepose_minival2014_100_cse.json
densepose_coco_2014_valminusminival_cse coco/val2014 coco_cse/densepose_valminusminival2014_cse.json
densepose_chimps densepose_chimps/images densepose_chimps/densepose_chimps_densepose.json
densepose_chimps_cse_train densepose_chimps/images densepose_chimps/densepose_chimps_cse_train.json
densepose_chimps_cse_val densepose_chimps/images densepose_chimps/densepose_chimps_cse_val.json
posetrack2017_train posetrack2017/posetrack_data_2017 posetrack2017/densepose_posetrack_train2017.json
posetrack2017_val posetrack2017/posetrack_data_2017 posetrack2017/densepose_posetrack_val2017.json
lvis_v05_train coco/train2017 lvis/lvis_v0.5_plus_dp_train.json
lvis_v05_val coco/val2017 lvis/lvis_v0.5_plus_dp_val.json
"""
)

BASE_DATASETS = _dataset_infos(
    """
base_coco_2017_train coco/train2017 coco/annotations/instances_train2017.json
base_coco_2017_val coco/val2017 coco/annotations/instances_val2017.json
base_coco_2017_val_100 coco/val2017 coco/annotations/instances_val2017_100.json
"""
)


def get_metadata(base_path):
    return {
        "densepose_transform_src": maybe_prepend_base_path(base_path, "UV_symmetry_transforms.mat"),
        "densepose_smpl_subdiv": maybe_prepend_base_path(base_path, "SMPL_subdiv.mat"),
        "densepose_smpl_subdiv_transform": maybe_prepend_base_path(
            base_path, "SMPL_SUBDIV_TRANSFORM.mat"
        ),
    }


def _load_coco_annotations(json_file):
    from pycocotools.coco import COCO

    timer = Timer()
    with contextlib.redirect_stdout(io.StringIO()):
        coco_api = COCO(json_file)
    if timer.seconds() > 1:
        logging.getLogger(__name__).info(
            "Loading {} takes {:.2f} seconds.".format(json_file, timer.seconds())
        )
    return coco_api


def _verify_annotations_have_unique_ids(json_file, anns):
    ann_ids = [ann["id"] for anns_per_image in anns for ann in anns_per_image]
    assert len(set(ann_ids)) == len(ann_ids), "Annotation ids in '{}' are not unique!".format(
        json_file
    )


def _maybe_add_bbox(obj, ann_dict):
    if "bbox" in ann_dict:
        obj["bbox"] = ann_dict["bbox"]
        obj["bbox_mode"] = BoxMode.XYWH_ABS


def _maybe_add_segm_keypoints_densepose(obj, ann_dict):
    if "segmentation" in ann_dict:
        segm = ann_dict["segmentation"]
        if not isinstance(segm, dict):
            segm = [poly for poly in segm if len(poly) % 2 == 0 and len(poly) >= 6]
        if isinstance(segm, dict) or len(segm) > 0:
            obj["segmentation"] = segm
    if "keypoints" in ann_dict:
        keypts = ann_dict["keypoints"]
        # Annotated x, y are integer pixel indices; +0.5 makes them continuous.
        for idx, v in enumerate(keypts):
            if idx % 3 != 2:
                keypts[idx] = v + 0.5
        obj["keypoints"] = keypts
    for key in DENSEPOSE_ALL_POSSIBLE_KEYS:
        if key in ann_dict:
            obj[key] = ann_dict[key]


def _combine_images_with_annotations(dataset_name, image_root, img_datas, ann_datas):
    dataset_dicts = []
    contains_video_frame_info = False
    for img_dict, ann_dicts in zip(img_datas, ann_datas):
        record = {
            "file_name": os.path.join(image_root, img_dict["file_name"]),
            "height": img_dict["height"],
            "width": img_dict["width"],
            "image_id": img_dict["id"],
            "dataset": dataset_name,
        }
        if "frame_id" in img_dict:
            record["frame_id"] = img_dict["frame_id"]
            record["video_id"] = img_dict.get("vid_id", None)
            contains_video_frame_info = True
        objs = []
        for ann_dict in ann_dicts:
            assert ann_dict["image_id"] == record["image_id"]
            assert ann_dict.get("ignore", 0) == 0
            obj = {key: ann_dict[key] for key in ["iscrowd", "category_id"] if key in ann_dict}
            _maybe_add_bbox(obj, ann_dict)
            _maybe_add_segm_keypoints_densepose(obj, ann_dict)
            objs.append(obj)
        record["annotations"] = objs
        dataset_dicts.append(record)
    if contains_video_frame_info:
        create_video_frame_mapping(dataset_name, dataset_dicts)
    return dataset_dicts


def get_contiguous_id_to_category_id_map(metadata):
    """Where several category ids share a contiguous id, the first one stands for it."""
    cont_id_2_cat_id = {}
    for cat_id, cont_id in metadata.thing_dataset_id_to_contiguous_id.items():
        cont_id_2_cat_id.setdefault(cont_id, cat_id)
    return cont_id_2_cat_id


def _remap_annotations(coco_api, category_id_map):
    """
    Keeps the annotations whose category id `category_id_map` has, under the id it gives,
    and rebuilds the index.
    """
    anns = []
    for ann in coco_api.dataset["annotations"]:
        if ann["category_id"] in category_id_map:
            ann["category_id"] = category_id_map[ann["category_id"]]
            anns.append(ann)
    coco_api.dataset["annotations"] = anns
    coco_api.createIndex()


def maybe_filter_categories_cocoapi(dataset_name, coco_api):
    """
    Drops what the dataset's "thing_dataset_id_to_contiguous_id" does not map. Of categories
    that map to the same contiguous id only one stays, and takes the others' annotations.
    """
    meta = MetadataCatalog.get(dataset_name)
    cont_id_2_cat_id = get_contiguous_id_to_category_id_map(meta)
    # category id -> the category id that stands for its contiguous id
    category_id_map = {
        cat_id: cont_id_2_cat_id[cont_id]
        for cat_id, cont_id in meta.thing_dataset_id_to_contiguous_id.items()
    }
    coco_api.dataset["categories"] = [
        cat
        for cat in coco_api.dataset["categories"]
        if cat["id"] in category_id_map and category_id_map[cat["id"]] == cat["id"]
    ]
    _remap_annotations(coco_api, category_id_map)


def maybe_filter_and_map_categories_cocoapi(dataset_name, coco_api):
    """
    Drops what the dataset's "thing_dataset_id_to_contiguous_id" does not map, and gives the
    rest its contiguous ids.
    """
    category_id_map = MetadataCatalog.get(dataset_name).thing_dataset_id_to_contiguous_id
    cats = []
    for cat in coco_api.dataset["categories"]:
        if cat["id"] in category_id_map:
            cat["id"] = category_id_map[cat["id"]]
            cats.append(cat)
    coco_api.dataset["categories"] = cats
    _remap_annotations(coco_api, category_id_map)


def create_video_frame_mapping(dataset_name, dataset_dicts):
    mapping = defaultdict(dict)
    for d in dataset_dicts:
        video_id = d.get("video_id")
        if video_id is not None:
            mapping[video_id][d["frame_id"]] = d["file_name"]
    MetadataCatalog.get(dataset_name).set(video_frame_mapping=mapping)


def load_coco_json(annotations_json_file: str, image_root: str, dataset_name: str):
    """
    Unlike detectron2's load_coco_json, this leaves the category ids as they are, so that
    datasets with different sets of categories can be combined later.
    """
    logger = logging.getLogger(__name__)
    coco_api = _load_coco_annotations(PathManager.get_local_path(annotations_json_file))
    meta = MetadataCatalog.get(dataset_name)
    meta.categories = {c["id"]: c["name"] for c in coco_api.loadCats(coco_api.getCatIds())}
    logger.info("Dataset {} categories: {}".format(dataset_name, meta.categories))
    img_ids = sorted(coco_api.imgs.keys())
    imgs = coco_api.loadImgs(img_ids)
    logger.info("Loaded {} images in COCO format from {}".format(len(imgs), annotations_json_file))
    anns = [coco_api.imgToAnns[img_id] for img_id in img_ids]
    # The COCO2014 minival and valminusminival files are known to repeat a few ids.
    if "minival" not in annotations_json_file:
        _verify_annotations_have_unique_ids(annotations_json_file, anns)
    return _combine_images_with_annotations(dataset_name, image_root, imgs, anns)


def register_dataset(dataset_data: CocoDatasetInfo, datasets_root: Optional[str] = None):
    annotations_fpath = maybe_prepend_base_path(datasets_root, dataset_data.annotations_fpath)
    images_root = maybe_prepend_base_path(datasets_root, dataset_data.images_root)

    def load_annotations():
        return load_coco_json(
            annotations_json_file=annotations_fpath,
            image_root=images_root,
            dataset_name=dataset_data.name,
        )

    DatasetCatalog.register(dataset_data.name, load_annotations)
    MetadataCatalog.get(dataset_data.name).set(
        json_file=annotations_fpath,
        image_root=images_root,
        **get_metadata(DENSEPOSE_METADATA_URL_PREFIX),
    )


def register_datasets(datasets_data, datasets_root: Optional[str] = None):
    for dataset_data in datasets_data:
        register_dataset(dataset_data, datasets_root)
