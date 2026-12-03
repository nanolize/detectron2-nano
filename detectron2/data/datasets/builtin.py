# Registers the datasets expected at fixed paths under the dataset root, with hard-coded
# metadata, so that their models can be used without the annotation files.
import os

from detectron2.data.catalog import DatasetCatalog, MetadataCatalog

from .builtin_meta import ADE20K_SEM_SEG_CATEGORIES, _get_builtin_metadata
from .cityscapes import load_cityscapes_instances, load_cityscapes_semantic
from .cityscapes_panoptic import register_all_cityscapes_panoptic
from .coco import load_sem_seg, register_coco_instances
from .coco_panoptic import register_coco_panoptic, register_coco_panoptic_separated
from .lvis import get_lvis_instances_meta, register_lvis_instances
from .pascal_voc import register_pascal_voc

# (dataset name after "coco_", image directory, split in the annotation file name)
_COCO_SPLITS = [
    ("2014_train", "train2014", "train2014"),
    ("2014_val", "val2014", "val2014"),
    ("2014_minival", "val2014", "minival2014"),
    ("2014_valminusminival", "val2014", "valminusminival2014"),
    ("2017_train", "train2017", "train2017"),
    ("2017_val", "val2017", "val2017"),
    ("2017_test", "test2017", "test2017"),
    ("2017_test-dev", "test2017", "test-dev2017"),
    ("2017_val_100", "val2017", "val2017_100"),
]

# metadata name -> dataset name -> (image root, annotation file)
_PREDEFINED_SPLITS_COCO = {
    "coco": {
        "coco_" + name: (
            "coco/" + image_dir,
            "coco/annotations/{}_{}.json".format(
                "image_info" if "test" in name else "instances", split
            ),
        )
        for name, image_dir, split in _COCO_SPLITS
    },
    "coco_person": {
        "keypoints_coco_" + name: (
            "coco/" + image_dir,
            f"coco/annotations/person_keypoints_{split}.json",
        )
        for name, image_dir, split in _COCO_SPLITS
        if "test" not in name
    },
}

# dataset name -> (panoptic PNG directory, panoptic json, directory of the semantic PNGs that
# datasets/prepare_panoptic_fpn.py makes of them)
_PREDEFINED_SPLITS_COCO_PANOPTIC = {
    f"coco_2017_{name}_panoptic": (
        "coco/panoptic_" + split,
        f"coco/annotations/panoptic_{split}.json",
        "coco/panoptic_stuff_" + split,
    )
    for name, split in [("train", "train2017"), ("val", "val2017"), ("val_100", "val2017_100")]
}


def _under(root, path):
    return os.path.join(root, path) if "://" not in path else path


def register_all_coco(root):
    for dataset_name, splits_per_dataset in _PREDEFINED_SPLITS_COCO.items():
        for key, (image_root, json_file) in splits_per_dataset.items():
            register_coco_instances(
                key,
                _get_builtin_metadata(dataset_name),
                _under(root, json_file),
                os.path.join(root, image_root),
            )

    for prefix, paths in _PREDEFINED_SPLITS_COCO_PANOPTIC.items():
        panoptic_root, panoptic_json, semantic_root = (os.path.join(root, p) for p in paths)
        instances_meta = MetadataCatalog.get(prefix[: -len("_panoptic")])
        image_root, instances_json = instances_meta.image_root, instances_meta.json_file
        register_coco_panoptic_separated(
            prefix,
            _get_builtin_metadata("coco_panoptic_separated"),
            image_root,
            panoptic_root,
            panoptic_json,
            semantic_root,
            instances_json,
        )
        register_coco_panoptic(
            prefix,
            _get_builtin_metadata("coco_panoptic_standard"),
            image_root,
            panoptic_root,
            panoptic_json,
            instances_json,
        )


# metadata name -> dataset name -> (image root, annotation file)
_PREDEFINED_SPLITS_LVIS = {
    meta_name: {
        name: ("coco/", "lvis/{}.json".format(name.replace("_test", "_image_info_test")))
        for name in names.split()
    }
    for meta_name, names in [
        ("lvis_v1", "lvis_v1_train lvis_v1_val lvis_v1_test_dev lvis_v1_test_challenge"),
        ("lvis_v0.5", "lvis_v0.5_train lvis_v0.5_val lvis_v0.5_val_rand_100 lvis_v0.5_test"),
        ("lvis_v0.5_cocofied", "lvis_v0.5_train_cocofied lvis_v0.5_val_cocofied"),
    ]
}


def register_all_lvis(root):
    for dataset_name, splits_per_dataset in _PREDEFINED_SPLITS_LVIS.items():
        for key, (image_root, json_file) in splits_per_dataset.items():
            register_lvis_instances(
                key,
                get_lvis_instances_meta(dataset_name),
                _under(root, json_file),
                os.path.join(root, image_root),
            )


def register_all_cityscapes(root):
    for split in ("train", "val", "test"):
        meta = _get_builtin_metadata("cityscapes")
        image_dir = os.path.join(root, f"cityscapes/leftImg8bit/{split}/")
        gt_dir = os.path.join(root, f"cityscapes/gtFine/{split}/")

        inst_key = f"cityscapes_fine_instance_seg_{split}"
        DatasetCatalog.register(
            inst_key,
            lambda x=image_dir, y=gt_dir: load_cityscapes_instances(
                x, y, from_json=True, to_polygons=True
            ),
        )
        MetadataCatalog.get(inst_key).set(
            image_dir=image_dir, gt_dir=gt_dir, evaluator_type="cityscapes_instance", **meta
        )

        sem_key = f"cityscapes_fine_sem_seg_{split}"
        DatasetCatalog.register(
            sem_key, lambda x=image_dir, y=gt_dir: load_cityscapes_semantic(x, y)
        )
        MetadataCatalog.get(sem_key).set(
            image_dir=image_dir,
            gt_dir=gt_dir,
            evaluator_type="cityscapes_sem_seg",
            ignore_label=255,
            **meta,
        )


def register_all_pascal_voc(root):
    for year, splits in [(2007, "trainval train val test"), (2012, "trainval train val")]:
        for split in splits.split():
            name = f"voc_{year}_{split}"
            register_pascal_voc(name, os.path.join(root, f"VOC{year}"), split, year)
            MetadataCatalog.get(name).evaluator_type = "pascal_voc"


def register_all_ade20k(root):
    root = os.path.join(root, "ADEChallengeData2016")
    for name, dirname in [("train", "training"), ("val", "validation")]:
        image_dir = os.path.join(root, "images", dirname)
        gt_dir = os.path.join(root, "annotations_detectron2", dirname)
        name = f"ade20k_sem_seg_{name}"
        DatasetCatalog.register(
            name, lambda x=image_dir, y=gt_dir: load_sem_seg(y, x, gt_ext="png", image_ext="jpg")
        )
        MetadataCatalog.get(name).set(
            stuff_classes=ADE20K_SEM_SEG_CATEGORIES[:],
            image_root=image_dir,
            sem_seg_root=gt_dir,
            evaluator_type="sem_seg",
            ignore_label=255,
        )


# Not when this file is run or loaded under another name.
if __name__.endswith(".builtin"):
    _root = os.path.expanduser(os.getenv("DETECTRON2_DATASETS", "datasets"))
    register_all_coco(_root)
    register_all_lvis(_root)
    register_all_cityscapes(_root)
    register_all_cityscapes_panoptic(_root)
    register_all_pascal_voc(_root)
    register_all_ade20k(_root)
