import json
import os

import pytest

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import (
    get_lvis_instances_meta,
    load_lvis_json,
    load_voc_instances,
    register_coco_panoptic,
    register_coco_panoptic_separated,
    register_lvis_instances,
    register_pascal_voc,
)
from detectron2.structures import BoxMode


def write_json(path, obj):
    with open(str(path), "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return str(path)


def write_text(path, text):
    with open(str(path), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def touch(path):
    with open(str(path), "wb") as f:
        f.write(b"")


@pytest.fixture
def catalog_names():
    names = []
    yield names
    for name in names:
        if name in DatasetCatalog:
            DatasetCatalog.pop(name)
        MetadataCatalog.pop(name, None)


# ---------------------------------------------------------------- COCO panoptic


def panoptic_content():
    return {
        "annotations": [
            {
                "image_id": "12",
                "file_name": "000012.png",
                "segments_info": [
                    {"id": 1, "category_id": 17, "area": 5, "iscrowd": 0},
                    {"id": 2, "category_id": 100, "area": 7, "iscrowd": 0},
                ],
            },
            {
                "image_id": 3,
                "file_name": "000003.png",
                "segments_info": [{"id": 9, "category_id": 92, "area": 1, "iscrowd": 1}],
            },
        ]
    }


def test_register_coco_panoptic_metadata_and_loading(tmp_path, catalog_names):
    name = "nz_panoptic_ds"
    catalog_names.append(name)
    image_root = tmp_path / "images"
    panoptic_root = tmp_path / "panoptic"
    image_root.mkdir()
    panoptic_root.mkdir()
    touch(image_root / "000012.jpg")
    touch(panoptic_root / "000012.png")
    panoptic_json = write_json(tmp_path / "panoptic.json", panoptic_content())
    metadata = {
        "thing_dataset_id_to_contiguous_id": {17: 0, 18: 1},
        "stuff_dataset_id_to_contiguous_id": {92: 2, 100: 3},
        "thing_classes": ["cat", "dog", "sky", "sea"],
    }

    assert name not in DatasetCatalog.list()
    register_coco_panoptic(
        name, metadata, str(image_root), str(panoptic_root), panoptic_json, "instances.json"
    )
    assert name in DatasetCatalog.list()
    meta = MetadataCatalog.get(name)
    assert meta.panoptic_root == str(panoptic_root)
    assert meta.image_root == str(image_root)
    assert meta.panoptic_json == panoptic_json
    assert meta.json_file == "instances.json"
    assert meta.evaluator_type == "coco_panoptic_seg"
    assert meta.ignore_label == 255
    assert meta.label_divisor == 1000
    assert meta.thing_classes == ["cat", "dog", "sky", "sea"]
    assert meta.thing_dataset_id_to_contiguous_id == {17: 0, 18: 1}
    assert meta.stuff_dataset_id_to_contiguous_id == {92: 2, 100: 3}

    dicts = DatasetCatalog.get(name)
    assert dicts == [
        {
            "file_name": os.path.join(str(image_root), "000012.jpg"),
            "image_id": 12,
            "pan_seg_file_name": os.path.join(str(panoptic_root), "000012.png"),
            "segments_info": [
                {"id": 1, "category_id": 0, "area": 5, "iscrowd": 0, "isthing": True},
                {"id": 2, "category_id": 3, "area": 7, "iscrowd": 0, "isthing": False},
            ],
        },
        {
            "file_name": os.path.join(str(image_root), "000003.jpg"),
            "image_id": 3,
            "pan_seg_file_name": os.path.join(str(panoptic_root), "000003.png"),
            "segments_info": [
                {"id": 9, "category_id": 2, "area": 1, "iscrowd": 1, "isthing": False}
            ],
        },
    ]


def test_register_coco_panoptic_instances_json_defaults_to_none(tmp_path, catalog_names):
    name = "nz_panoptic_default_ds"
    catalog_names.append(name)
    register_coco_panoptic(name, {}, "images", "panoptic", str(tmp_path / "missing.json"))
    meta = MetadataCatalog.get(name)
    assert meta.as_dict() == {
        "name": name,
        "panoptic_root": "panoptic",
        "image_root": "images",
        "panoptic_json": str(tmp_path / "missing.json"),
        "json_file": None,
        "evaluator_type": "coco_panoptic_seg",
        "ignore_label": 255,
        "label_divisor": 1000,
    }
    # the json file is read only when the dataset is asked for
    with pytest.raises(OSError):
        DatasetCatalog.get(name)


def test_register_coco_panoptic_requires_first_image_and_label_files(tmp_path, catalog_names):
    image_root = tmp_path / "images"
    panoptic_root = tmp_path / "panoptic"
    image_root.mkdir()
    panoptic_root.mkdir()
    panoptic_json = write_json(tmp_path / "panoptic.json", panoptic_content())
    empty_json = write_json(tmp_path / "empty.json", {"annotations": []})
    metadata = {
        "thing_dataset_id_to_contiguous_id": {17: 0},
        "stuff_dataset_id_to_contiguous_id": {92: 1, 100: 2},
    }
    for name, json_file in [
        ("nz_panoptic_missing_files_ds", panoptic_json),
        ("nz_panoptic_no_annotations_ds", empty_json),
    ]:
        catalog_names.append(name)
        register_coco_panoptic(name, metadata, str(image_root), str(panoptic_root), json_file)

    # the first image is missing
    with pytest.raises(AssertionError) as info:
        DatasetCatalog.get("nz_panoptic_missing_files_ds")
    assert os.path.join(str(image_root), "000012.jpg") in str(info.value)

    # the image is there, its label file is not
    touch(image_root / "000012.jpg")
    with pytest.raises(AssertionError) as info:
        DatasetCatalog.get("nz_panoptic_missing_files_ds")
    assert os.path.join(str(panoptic_root), "000012.png") in str(info.value)

    # both are there
    touch(panoptic_root / "000012.png")
    assert [d["image_id"] for d in DatasetCatalog.get("nz_panoptic_missing_files_ds")] == [12, 3]

    with pytest.raises(AssertionError) as info:
        DatasetCatalog.get("nz_panoptic_no_annotations_ds")
    assert "No images found in {}!".format(str(image_root)) in str(info.value)


def test_register_coco_panoptic_separated(tmp_path, catalog_names):
    name = "nz_separated_ds"
    catalog_names.extend([name + "_separated", name + "_stuffonly"])
    image_root = tmp_path / "images"
    sem_seg_root = tmp_path / "stuff"
    image_root.mkdir()
    sem_seg_root.mkdir()
    for stem in ["a", "b"]:
        touch(image_root / (stem + ".jpg"))
        touch(sem_seg_root / (stem + ".png"))
    instances_json = write_json(
        tmp_path / "instances.json",
        {
            "images": [
                {"id": 2, "file_name": "b.jpg", "height": 4, "width": 5},
                {"id": 1, "file_name": "a.jpg", "height": 6, "width": 7},
            ],
            "categories": [{"id": 4, "name": "cat"}, {"id": 9, "name": "dog"}],
            "annotations": [
                {"id": 1, "image_id": 2, "category_id": 9, "bbox": [0, 0, 2, 3], "iscrowd": 0}
            ],
        },
    )
    metadata = {"stuff_classes": ["things", "sky"]}

    register_coco_panoptic_separated(
        name,
        metadata,
        str(image_root),
        "panoptic_root",
        "panoptic.json",
        str(sem_seg_root),
        instances_json,
    )
    registered = DatasetCatalog.list()
    assert name + "_separated" in registered
    assert name + "_stuffonly" in registered
    assert name not in registered

    assert MetadataCatalog.get(name + "_separated").as_dict() == {
        "name": name + "_separated",
        "panoptic_root": "panoptic_root",
        "image_root": str(image_root),
        "panoptic_json": "panoptic.json",
        "sem_seg_root": str(sem_seg_root),
        "json_file": instances_json,
        "evaluator_type": "coco_panoptic_seg",
        "ignore_label": 255,
        "stuff_classes": ["things", "sky"],
    }
    assert MetadataCatalog.get(name + "_stuffonly").as_dict() == {
        "name": name + "_stuffonly",
        "sem_seg_root": str(sem_seg_root),
        "image_root": str(image_root),
        "evaluator_type": "sem_seg",
        "ignore_label": 255,
        "stuff_classes": ["things", "sky"],
    }

    stuff_only = DatasetCatalog.get(name + "_stuffonly")
    assert stuff_only == [
        {
            "file_name": os.path.join(str(image_root), stem + ".jpg"),
            "sem_seg_file_name": os.path.join(str(sem_seg_root), stem + ".png"),
        }
        for stem in ["a", "b"]
    ]

    separated = DatasetCatalog.get(name + "_separated")
    assert separated == [
        {
            "file_name": os.path.join(str(image_root), "a.jpg"),
            "height": 6,
            "width": 7,
            "image_id": 1,
            "annotations": [],
            "sem_seg_file_name": os.path.join(str(sem_seg_root), "a.png"),
        },
        {
            "file_name": os.path.join(str(image_root), "b.jpg"),
            "height": 4,
            "width": 5,
            "image_id": 2,
            "annotations": [
                {
                    "iscrowd": 0,
                    "bbox": [0, 0, 2, 3],
                    "category_id": 1,
                    "bbox_mode": BoxMode.XYWH_ABS,
                }
            ],
            "sem_seg_file_name": os.path.join(str(sem_seg_root), "b.png"),
        },
    ]
    # loading the instances also fills in the classes of the separated dataset
    meta = MetadataCatalog.get(name + "_separated")
    assert meta.thing_classes == ["cat", "dog"]
    assert meta.thing_dataset_id_to_contiguous_id == {4: 0, 9: 1}


# ------------------------------------------------------------------------ LVIS


def lvis_content():
    return {
        "images": [
            {
                "id": 4,
                "height": 8,
                "width": 9,
                "coco_url": "http://images.cocodataset.org/val2017/000000000004.jpg",
                "neg_category_ids": [3],
                "not_exhaustive_category_ids": [5],
            },
            {
                "id": 2,
                "height": 6,
                "width": 7,
                "coco_url": "http://images.cocodataset.org/train2017/000000000002.jpg",
            },
        ],
        "categories": [
            {"id": 1, "name": "a", "synonyms": ["a"]},
            {"id": 90, "name": "b", "synonyms": ["b"]},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 4,
                "category_id": 90,
                "bbox": [1, 2, 3, 4],
                "area": 12,
                "segmentation": [[1, 2, 4, 2, 4, 6, 1, 6]],
                "extra": "e",
            },
            {
                "id": 2,
                "image_id": 4,
                "category_id": 1,
                "bbox": [0, 0, 2, 2],
                "area": 4,
                "segmentation": [[0, 0, 2, 0, 2, 2]],
                "extra": "f",
            },
        ],
    }


def test_load_lvis_json_without_dataset_name(tmp_path):
    json_file = write_json(tmp_path / "lvis.json", lvis_content())
    dicts = load_lvis_json(json_file, "root/")
    # sorted by image id; the split folder of the url is appended to the image root
    assert dicts == [
        {
            "file_name": os.path.join("root/train2017", "000000000002.jpg"),
            "height": 6,
            "width": 7,
            "not_exhaustive_category_ids": [],
            "neg_category_ids": [],
            "image_id": 2,
            "annotations": [],
        },
        {
            "file_name": os.path.join("root/val2017", "000000000004.jpg"),
            "height": 8,
            "width": 9,
            "not_exhaustive_category_ids": [5],
            "neg_category_ids": [3],
            "image_id": 4,
            "annotations": [
                {
                    "bbox": [1, 2, 3, 4],
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "category_id": 89,  # 1-indexed ids become 0-indexed
                    "segmentation": [[1, 2, 4, 2, 4, 6, 1, 6]],
                },
                {
                    "bbox": [0, 0, 2, 2],
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "category_id": 0,
                    "segmentation": [[0, 0, 2, 0, 2, 2]],
                },
            ],
        },
    ]


def test_load_lvis_json_extra_annotation_keys(tmp_path):
    json_file = write_json(tmp_path / "lvis.json", lvis_content())
    dicts = load_lvis_json(json_file, "root/", None, ["extra", "area"])
    annotations = dicts[1]["annotations"]
    assert [a["extra"] for a in annotations] == ["e", "f"]
    assert [a["area"] for a in annotations] == [12, 4]
    assert sorted(annotations[0].keys()) == [
        "area",
        "bbox",
        "bbox_mode",
        "category_id",
        "extra",
        "segmentation",
    ]
    # a key that an annotation does not have cannot be loaded
    with pytest.raises(KeyError):
        load_lvis_json(json_file, "root/", None, ["no_such_key"])


def test_load_lvis_json_with_dataset_name_sets_metadata(tmp_path, catalog_names):
    json_file = write_json(tmp_path / "lvis.json", lvis_content())

    cocofied = "nz_lvis_v0.5_val_cocofied"
    catalog_names.append(cocofied)
    dicts = load_lvis_json(json_file, "root/", cocofied)
    # a cocofied dataset uses COCO's mapping of category ids
    assert [a["category_id"] for a in dicts[1]["annotations"]] == [79, 0]
    meta = MetadataCatalog.get(cocofied)
    assert len(meta.thing_classes) == 80
    assert meta.thing_classes[0] == "person"
    assert meta.thing_classes[79] == "toothbrush"
    assert meta.thing_dataset_id_to_contiguous_id[90] == 79

    v1 = "nz_lvis_v1_val"
    catalog_names.append(v1)
    dicts = load_lvis_json(json_file, "root/", v1)
    assert [a["category_id"] for a in dicts[1]["annotations"]] == [89, 0]
    meta = MetadataCatalog.get(v1)
    assert len(meta.thing_classes) == 1203
    assert meta.thing_classes[:3] == ["aerosol_can", "air_conditioner", "airplane"]
    assert meta.get("thing_dataset_id_to_contiguous_id") is None

    with pytest.raises(ValueError) as info:
        load_lvis_json(json_file, "root/", "nz_unknown_flavour")
    assert str(info.value) == "No built-in metadata for dataset nz_unknown_flavour"


def test_load_lvis_json_rejects_invalid_polygon(tmp_path):
    content = lvis_content()
    content["annotations"][0]["segmentation"] = [[1, 2, 4, 2, 4, 6, 1, 6], [1, 2, 3, 4]]
    json_file = write_json(tmp_path / "bad.json", content)
    with pytest.raises(AssertionError) as info:
        load_lvis_json(json_file, "root/")
    assert "Annotation contains an invalid polygon with < 3 points" in str(info.value)


def test_get_lvis_instances_meta_versions():
    v05 = get_lvis_instances_meta("lvis_v0.5")
    assert sorted(v05.keys()) == ["thing_classes"]
    assert len(v05["thing_classes"]) == 1230
    assert v05["thing_classes"][:3] == ["acorn", "aerosol_can", "air_conditioner"]
    assert v05["thing_classes"][-1] == "zucchini"

    v1 = get_lvis_instances_meta("lvis_v1")
    assert sorted(v1.keys()) == ["class_image_count", "thing_classes"]
    assert len(v1["thing_classes"]) == 1203
    assert v1["thing_classes"][:3] == ["aerosol_can", "air_conditioner", "airplane"]
    assert v1["thing_classes"][-1] == "zucchini"
    assert len(v1["class_image_count"]) == 1203
    assert v1["class_image_count"][:3] == [
        {"id": 1, "image_count": 64},
        {"id": 2, "image_count": 364},
        {"id": 3, "image_count": 1911},
    ]
    assert v1["class_image_count"][-1] == {"id": 1203, "image_count": 81}

    # "cocofied" wins over the version in the name
    cocofied = get_lvis_instances_meta("lvis_v0.5_cocofied")
    assert sorted(cocofied.keys()) == [
        "thing_classes",
        "thing_colors",
        "thing_dataset_id_to_contiguous_id",
    ]
    assert len(cocofied["thing_classes"]) == 80
    assert cocofied["thing_classes"][:3] == ["person", "bicycle", "car"]
    assert cocofied["thing_colors"][:2] == [[220, 20, 60], [119, 11, 32]]
    assert len(cocofied["thing_dataset_id_to_contiguous_id"]) == 80
    assert cocofied["thing_dataset_id_to_contiguous_id"][1] == 0
    assert cocofied["thing_dataset_id_to_contiguous_id"][90] == 79


def test_get_lvis_instances_meta_unknown_name():
    with pytest.raises(ValueError) as info:
        get_lvis_instances_meta("lvis_v2")
    assert str(info.value) == "No built-in metadata for dataset lvis_v2"
    with pytest.raises(ValueError) as info:
        get_lvis_instances_meta("")
    assert str(info.value) == "No built-in metadata for dataset "


def test_register_lvis_instances(tmp_path, catalog_names):
    name = "nz_registered_lvis_v0.5_val"
    catalog_names.append(name)
    json_file = str(tmp_path / "lvis.json")

    register_lvis_instances(name, {"thing_classes": ["x", "y"]}, json_file, "root/")
    assert name in DatasetCatalog.list()
    assert MetadataCatalog.get(name).as_dict() == {
        "name": name,
        "json_file": json_file,
        "image_root": "root/",
        "evaluator_type": "lvis",
        "thing_classes": ["x", "y"],
    }

    # the file is read when the dataset is asked for; the metadata the loader sets for
    # a v0.5 dataset then disagrees with the classes given at registration
    write_json(json_file, lvis_content())
    with pytest.raises(AssertionError):
        DatasetCatalog.get(name)


def test_register_lvis_instances_loads_dataset(tmp_path, catalog_names):
    name = "nz_registered_lvis_v1_val"
    catalog_names.append(name)
    json_file = write_json(tmp_path / "lvis.json", lvis_content())
    register_lvis_instances(name, {}, json_file, "root/")
    dicts = DatasetCatalog.get(name)
    assert [d["image_id"] for d in dicts] == [2, 4]
    assert [d["file_name"] for d in dicts] == [
        os.path.join("root/train2017", "000000000002.jpg"),
        os.path.join("root/val2017", "000000000004.jpg"),
    ]
    assert [a["category_id"] for a in dicts[1]["annotations"]] == [89, 0]
    assert len(MetadataCatalog.get(name).thing_classes) == 1203


# ------------------------------------------------------------------ Pascal VOC

VOC_XML = (
    "<annotation><size><width>{width}</width><height>{height}</height><depth>3</depth></size>"
    "{objects}</annotation>"
)
VOC_OBJECT = (
    "<object><name>{name}</name><difficult>{difficult}</difficult><bndbox>"
    "<xmin>{box[0]}</xmin><ymin>{box[1]}</ymin><xmax>{box[2]}</xmax><ymax>{box[3]}</ymax>"
    "</bndbox></object>"
)


def make_voc(root):
    (root / "ImageSets" / "Main").mkdir(parents=True)
    (root / "Annotations").mkdir()
    write_text(root / "ImageSets" / "Main" / "trainval.txt", "000002\n000001\n")
    write_text(
        root / "Annotations" / "000001.xml",
        VOC_XML.format(
            width=50,
            height=40,
            objects=VOC_OBJECT.format(name="dog", difficult=1, box=(1, 2, 30, 40))
            + VOC_OBJECT.format(name="cat", difficult=0, box=(5.5, 6, 7, 8)),
        ),
    )
    write_text(root / "Annotations" / "000002.xml", VOC_XML.format(width=9, height=8, objects=""))
    return str(root)


def test_load_voc_instances(tmp_path):
    dirname = make_voc(tmp_path / "VOC")
    dicts = load_voc_instances(dirname, "trainval", ["cat", "dog"])
    # in the order of the split file; boxes move from 1-based pixels to coordinates,
    # and a difficult object is kept
    assert dicts == [
        {
            "file_name": os.path.join(dirname, "JPEGImages", "000002.jpg"),
            "image_id": "000002",
            "height": 8,
            "width": 9,
            "annotations": [],
        },
        {
            "file_name": os.path.join(dirname, "JPEGImages", "000001.jpg"),
            "image_id": "000001",
            "height": 40,
            "width": 50,
            "annotations": [
                {"category_id": 1, "bbox": [0.0, 1.0, 30.0, 40.0], "bbox_mode": BoxMode.XYXY_ABS},
                {"category_id": 0, "bbox": [4.5, 5.0, 7.0, 8.0], "bbox_mode": BoxMode.XYXY_ABS},
            ],
        },
    ]
    assert all(isinstance(d["image_id"], str) for d in dicts)
    assert all(isinstance(v, float) for v in dicts[1]["annotations"][0]["bbox"])

    # the index of a class follows the names given, also as a tuple
    dicts = load_voc_instances(dirname, "trainval", ("bird", "dog", "cat"))
    assert [a["category_id"] for a in dicts[1]["annotations"]] == [1, 2]


def test_load_voc_instances_rejects_unknown_class_and_split(tmp_path):
    dirname = make_voc(tmp_path / "VOC")
    with pytest.raises(ValueError):
        load_voc_instances(dirname, "trainval", ["cat"])
    with pytest.raises(OSError):
        load_voc_instances(dirname, "test", ["cat", "dog"])


def test_register_pascal_voc(tmp_path, catalog_names):
    dirname = make_voc(tmp_path / "VOC")

    default_name = "nz_voc_default_classes"
    catalog_names.append(default_name)
    register_pascal_voc(default_name, dirname, "trainval", 2007)
    assert default_name in DatasetCatalog.list()
    assert MetadataCatalog.get(default_name).as_dict() == {
        "name": default_name,
        "thing_classes": [
            "aeroplane",
            "bicycle",
            "bird",
            "boat",
            "bottle",
            "bus",
            "car",
            "cat",
            "chair",
            "cow",
            "diningtable",
            "dog",
            "horse",
            "motorbike",
            "person",
            "pottedplant",
            "sheep",
            "sofa",
            "train",
            "tvmonitor",
        ],
        "dirname": dirname,
        "year": 2007,
        "split": "trainval",
    }
    dicts = DatasetCatalog.get(default_name)
    assert [d["image_id"] for d in dicts] == ["000002", "000001"]
    # dog and cat among the twenty default classes
    assert [a["category_id"] for a in dicts[1]["annotations"]] == [11, 7]

    custom_name = "nz_voc_custom_classes"
    catalog_names.append(custom_name)
    register_pascal_voc(custom_name, dirname, "trainval", 2012, class_names=("dog", "cat"))
    meta = MetadataCatalog.get(custom_name)
    assert meta.thing_classes == ["dog", "cat"]
    assert meta.year == 2012
    assert meta.split == "trainval"
    dicts = DatasetCatalog.get(custom_name)
    assert [a["category_id"] for a in dicts[1]["annotations"]] == [0, 1]


# ------------------------------------------------------- built-in registration


def datasets_root():
    return os.path.expanduser(os.getenv("DETECTRON2_DATASETS", "datasets"))


def test_builtin_datasets_are_registered():
    registered = set(DatasetCatalog.list())
    expected = {
        "coco_2014_train",
        "coco_2014_val",
        "coco_2014_minival",
        "coco_2014_valminusminival",
        "coco_2017_train",
        "coco_2017_val",
        "coco_2017_test",
        "coco_2017_test-dev",
        "coco_2017_val_100",
        "keypoints_coco_2014_train",
        "keypoints_coco_2014_val",
        "keypoints_coco_2014_minival",
        "keypoints_coco_2014_valminusminival",
        "keypoints_coco_2017_train",
        "keypoints_coco_2017_val",
        "keypoints_coco_2017_val_100",
        "coco_2017_train_panoptic",
        "coco_2017_train_panoptic_separated",
        "coco_2017_train_panoptic_stuffonly",
        "coco_2017_val_panoptic",
        "coco_2017_val_panoptic_separated",
        "coco_2017_val_panoptic_stuffonly",
        "coco_2017_val_100_panoptic",
        "coco_2017_val_100_panoptic_separated",
        "coco_2017_val_100_panoptic_stuffonly",
        "lvis_v1_train",
        "lvis_v1_val",
        "lvis_v1_test_dev",
        "lvis_v1_test_challenge",
        "lvis_v0.5_train",
        "lvis_v0.5_val",
        "lvis_v0.5_val_rand_100",
        "lvis_v0.5_test",
        "lvis_v0.5_train_cocofied",
        "lvis_v0.5_val_cocofied",
        "cityscapes_fine_instance_seg_train",
        "cityscapes_fine_instance_seg_val",
        "cityscapes_fine_instance_seg_test",
        "cityscapes_fine_sem_seg_train",
        "cityscapes_fine_sem_seg_val",
        "cityscapes_fine_sem_seg_test",
        "voc_2007_trainval",
        "voc_2007_train",
        "voc_2007_val",
        "voc_2007_test",
        "voc_2012_trainval",
        "voc_2012_train",
        "voc_2012_val",
        "ade20k_sem_seg_train",
        "ade20k_sem_seg_val",
    }
    assert expected - registered == set()
    # the metadata the loader would set agrees with what the registration gave
    assert get_lvis_instances_meta("lvis_v1")["thing_classes"] == (
        MetadataCatalog.get("lvis_v1_val").thing_classes
    )


def test_builtin_coco_metadata():
    root = datasets_root()
    meta = MetadataCatalog.get("coco_2017_val")
    assert meta.json_file == os.path.join(root, "coco/annotations/instances_val2017.json")
    assert meta.image_root == os.path.join(root, "coco/val2017")
    assert meta.evaluator_type == "coco"
    assert len(meta.thing_classes) == 80
    assert meta.thing_classes[:3] == ["person", "bicycle", "car"]
    assert meta.thing_colors[:2] == [[220, 20, 60], [119, 11, 32]]
    assert len(meta.thing_dataset_id_to_contiguous_id) == 80
    assert meta.thing_dataset_id_to_contiguous_id[90] == 79

    keypoints = MetadataCatalog.get("keypoints_coco_2017_val")
    assert keypoints.json_file == os.path.join(
        root, "coco/annotations/person_keypoints_val2017.json"
    )
    assert keypoints.thing_classes == ["person"]
    assert len(keypoints.keypoint_names) == 17
    assert tuple(keypoints.keypoint_names[:3]) == ("nose", "left_eye", "right_eye")
    assert len(keypoints.keypoint_flip_map) == 8
    assert tuple(keypoints.keypoint_flip_map[0]) == ("left_eye", "right_eye")

    panoptic = MetadataCatalog.get("coco_2017_val_panoptic")
    assert panoptic.panoptic_root == os.path.join(root, "coco/panoptic_val2017")
    assert panoptic.panoptic_json == os.path.join(root, "coco/annotations/panoptic_val2017.json")
    assert panoptic.image_root == os.path.join(root, "coco/val2017")
    assert panoptic.json_file == os.path.join(root, "coco/annotations/instances_val2017.json")
    assert panoptic.evaluator_type == "coco_panoptic_seg"
    assert panoptic.ignore_label == 255
    assert panoptic.label_divisor == 1000
    assert len(panoptic.thing_classes) == 133
    assert len(panoptic.stuff_classes) == 133
    assert len(panoptic.thing_dataset_id_to_contiguous_id) == 80
    assert len(panoptic.stuff_dataset_id_to_contiguous_id) == 53
    assert panoptic.stuff_dataset_id_to_contiguous_id[92] == 80

    separated = MetadataCatalog.get("coco_2017_val_panoptic_separated")
    assert separated.sem_seg_root == os.path.join(root, "coco/panoptic_stuff_val2017")
    assert separated.evaluator_type == "coco_panoptic_seg"
    assert separated.ignore_label == 255
    assert len(separated.stuff_classes) == 54
    assert separated.stuff_classes[:3] == ["things", "banner", "blanket"]
    assert separated.stuff_dataset_id_to_contiguous_id[0] == 0
    assert separated.stuff_dataset_id_to_contiguous_id[92] == 1
    assert len(separated.thing_classes) == 80

    stuff_only = MetadataCatalog.get("coco_2017_val_panoptic_stuffonly")
    assert stuff_only.sem_seg_root == os.path.join(root, "coco/panoptic_stuff_val2017")
    assert stuff_only.image_root == os.path.join(root, "coco/val2017")
    assert stuff_only.evaluator_type == "sem_seg"
    assert stuff_only.ignore_label == 255


def test_builtin_lvis_cityscapes_voc_ade20k_metadata():
    root = datasets_root()
    lvis_v1 = MetadataCatalog.get("lvis_v1_val")
    assert lvis_v1.json_file == os.path.join(root, "lvis/lvis_v1_val.json")
    assert lvis_v1.image_root == os.path.join(root, "coco/")
    assert lvis_v1.evaluator_type == "lvis"
    assert len(lvis_v1.thing_classes) == 1203
    assert len(lvis_v1.class_image_count) == 1203
    assert len(MetadataCatalog.get("lvis_v0.5_val").thing_classes) == 1230
    cocofied = MetadataCatalog.get("lvis_v0.5_val_cocofied")
    assert cocofied.json_file == os.path.join(root, "lvis/lvis_v0.5_val_cocofied.json")
    assert len(cocofied.thing_classes) == 80

    instance = MetadataCatalog.get("cityscapes_fine_instance_seg_val")
    assert instance.image_dir == os.path.join(root, "cityscapes/leftImg8bit/val/")
    assert instance.gt_dir == os.path.join(root, "cityscapes/gtFine/val/")
    assert instance.evaluator_type == "cityscapes_instance"
    assert len(instance.thing_classes) == 8
    assert instance.thing_classes[:3] == ["person", "rider", "car"]
    sem_seg = MetadataCatalog.get("cityscapes_fine_sem_seg_val")
    assert sem_seg.evaluator_type == "cityscapes_sem_seg"
    assert sem_seg.ignore_label == 255
    assert len(sem_seg.stuff_classes) == 19
    assert sem_seg.stuff_classes[:3] == ["road", "sidewalk", "building"]

    voc = MetadataCatalog.get("voc_2007_test")
    assert voc.dirname == os.path.join(root, "VOC2007")
    assert voc.year == 2007
    assert voc.split == "test"
    assert voc.evaluator_type == "pascal_voc"
    assert len(voc.thing_classes) == 20
    assert voc.thing_classes[0] == "aeroplane"
    assert voc.thing_classes[19] == "tvmonitor"
    voc_2012 = MetadataCatalog.get("voc_2012_val")
    assert voc_2012.dirname == os.path.join(root, "VOC2012")
    assert voc_2012.year == 2012
    assert voc_2012.split == "val"

    ade = MetadataCatalog.get("ade20k_sem_seg_val")
    assert ade.image_root == os.path.join(root, "ADEChallengeData2016", "images", "validation")
    assert ade.sem_seg_root == os.path.join(
        root, "ADEChallengeData2016", "annotations_detectron2", "validation"
    )
    assert ade.evaluator_type == "sem_seg"
    assert ade.ignore_label == 255
    assert len(ade.stuff_classes) == 150
    assert ade.stuff_classes[:3] == ["wall", "building", "sky"]
