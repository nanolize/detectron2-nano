import json
import os

import numpy as np
import pycocotools.mask as mask_util
import pytest

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import (
    convert_to_coco_json,
    load_coco_json,
    load_sem_seg,
    register_coco_instances,
)
from detectron2.structures import BoxMode


def write_json(path, obj):
    with open(str(path), "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return str(path)


def read_json(path):
    with open(str(path), "r", encoding="utf-8") as f:
        return json.load(f)


def coco_content():
    return {
        "images": [
            {"id": 7, "file_name": "b.jpg", "height": 20, "width": 30},
            {"id": 3, "file_name": "a.jpg", "height": 10, "width": 12},
            {"id": 9, "file_name": "c.jpg", "height": 5, "width": 6},
        ],
        "categories": [{"id": 5, "name": "dog"}, {"id": 2, "name": "cat"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 7,
                "category_id": 5,
                "bbox": [1, 2, 3, 4],
                "iscrowd": 0,
                "area": 12,
                "segmentation": [[1, 2, 4, 2, 4, 6, 1, 6], [1, 2, 3, 4]],
            },
            {
                "id": 2,
                "image_id": 3,
                "category_id": 2,
                "bbox": [0, 0, 5, 5],
                "iscrowd": 1,
                "area": 25,
                "segmentation": {"counts": [0, 25, 95], "size": [10, 12]},
                "keypoints": [1, 2, 2, 3, 4, 0],
                "score": 0.5,
            },
            {
                "id": 3,
                "image_id": 7,
                "category_id": 2,
                "bbox": [0, 0, 2, 2],
                "iscrowd": 0,
                "segmentation": [[1, 2, 3, 4]],
            },
        ],
    }


@pytest.fixture
def catalog_names():
    names = []
    yield names
    for name in names:
        if name in DatasetCatalog:
            DatasetCatalog.pop(name)
        MetadataCatalog.pop(name, None)


def test_load_coco_json_without_dataset_name(tmp_path):
    json_file = write_json(tmp_path / "c.json", coco_content())
    dicts = load_coco_json(json_file, "imgs")

    # images come sorted by id, each with the image root joined to its file name
    assert [d["image_id"] for d in dicts] == [3, 7, 9]
    assert [d["file_name"] for d in dicts] == [
        os.path.join("imgs", "a.jpg"),
        os.path.join("imgs", "b.jpg"),
        os.path.join("imgs", "c.jpg"),
    ]
    assert [(d["height"], d["width"]) for d in dicts] == [(10, 12), (20, 30), (5, 6)]
    assert sorted(dicts[0].keys()) == ["annotations", "file_name", "height", "image_id", "width"]

    # the crowd annotation: uncompressed RLE is compressed, keypoint x/y get +0.5
    (crowd,) = dicts[0]["annotations"]
    assert sorted(crowd.keys()) == [
        "bbox",
        "bbox_mode",
        "category_id",
        "iscrowd",
        "keypoints",
        "segmentation",
    ]
    assert crowd["iscrowd"] == 1
    assert crowd["bbox"] == [0, 0, 5, 5]
    assert crowd["bbox_mode"] == BoxMode.XYWH_ABS
    assert crowd["category_id"] == 2  # ids of the file stay as they are
    assert crowd["keypoints"] == [1.5, 2.5, 2, 3.5, 4.5, 0]
    assert crowd["segmentation"]["size"] == [10, 12]
    assert isinstance(crowd["segmentation"]["counts"], bytes)
    expected = np.zeros(120, dtype=np.uint8)
    expected[:25] = 1
    expected = expected.reshape((10, 12), order="F")
    assert np.array_equal(mask_util.decode(crowd["segmentation"]), expected)

    # the polygon with fewer than 3 points is dropped from the instance, and the
    # instance that has no valid polygon left is dropped altogether
    assert dicts[1]["annotations"] == [
        {
            "iscrowd": 0,
            "bbox": [1, 2, 3, 4],
            "category_id": 5,
            "segmentation": [[1, 2, 4, 2, 4, 6, 1, 6]],
            "bbox_mode": BoxMode.XYWH_ABS,
        }
    ]
    # an image without annotations keeps an empty list
    assert dicts[2]["annotations"] == []


def test_load_coco_json_with_dataset_name_maps_categories(tmp_path, catalog_names):
    name = "nz_coco_named_ds"
    catalog_names.append(name)
    json_file = write_json(tmp_path / "c.json", coco_content())
    dicts = load_coco_json(json_file, "imgs", name, ["score", "area"])

    meta = MetadataCatalog.get(name)
    assert meta.thing_classes == ["cat", "dog"]  # sorted by category id
    assert meta.thing_dataset_id_to_contiguous_id == {2: 0, 5: 1}

    (crowd,) = dicts[0]["annotations"]
    assert crowd["category_id"] == 0
    assert crowd["score"] == 0.5
    assert crowd["area"] == 25
    (dog,) = dicts[1]["annotations"]
    assert dog["category_id"] == 1
    assert dog["area"] == 12
    assert "score" not in dog  # an extra key is taken only where the annotation has it


def test_load_coco_json_extra_keys_are_not_loaded_by_default(tmp_path):
    json_file = write_json(tmp_path / "c.json", coco_content())
    dicts = load_coco_json(json_file, "")
    assert dicts[0]["file_name"] == "a.jpg"
    for d in dicts:
        for anno in d["annotations"]:
            assert "score" not in anno
            assert "area" not in anno
            assert "id" not in anno
            assert "image_id" not in anno
    assert sum(len(d["annotations"]) for d in dicts) == 2


def test_load_coco_json_contiguous_ids_keep_their_order(tmp_path, catalog_names):
    name = "nz_coco_contiguous_ds"
    catalog_names.append(name)
    content = {
        "images": [{"id": 1, "file_name": "x.png", "height": 4, "width": 4}],
        "categories": [{"id": 2, "name": "second"}, {"id": 1, "name": "first"}],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 2, "bbox": [0, 0, 1, 1], "iscrowd": 0},
            {"id": 11, "image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2], "iscrowd": 0},
        ],
    }
    json_file = write_json(tmp_path / "c.json", content)
    dicts = load_coco_json(json_file, "root", name)
    xywh = BoxMode.XYWH_ABS
    assert MetadataCatalog.get(name).thing_classes == ["first", "second"]
    assert MetadataCatalog.get(name).thing_dataset_id_to_contiguous_id == {1: 0, 2: 1}
    assert dicts == [
        {
            "file_name": os.path.join("root", "x.png"),
            "height": 4,
            "width": 4,
            "image_id": 1,
            "annotations": [
                {"iscrowd": 0, "bbox": [0, 0, 1, 1], "category_id": 1, "bbox_mode": xywh},
                {"iscrowd": 0, "bbox": [1, 1, 2, 2], "category_id": 0, "bbox_mode": xywh},
            ],
        }
    ]


def test_load_coco_json_empty_bbox_is_rejected(tmp_path):
    content = coco_content()
    content["annotations"][0]["bbox"] = []
    json_file = write_json(tmp_path / "c.json", content)
    with pytest.raises(ValueError) as info:
        load_coco_json(json_file, "imgs")
    assert str(info.value) == (
        "One annotation of image 7 contains empty 'bbox' value! "
        "This json does not have valid COCO format."
    )


def test_load_coco_json_unknown_category_is_rejected_only_with_dataset_name(
    tmp_path, catalog_names
):
    name = "nz_coco_unknown_cat_ds"
    catalog_names.append(name)
    content = coco_content()
    content["annotations"][0]["category_id"] = 9
    json_file = write_json(tmp_path / "c.json", content)

    # without a dataset name no mapping is applied and the id is passed on
    dicts = load_coco_json(json_file, "imgs")
    assert dicts[1]["annotations"][0]["category_id"] == 9

    with pytest.raises(KeyError) as info:
        load_coco_json(json_file, "imgs", name)
    assert info.value.args[0] == (
        "Encountered category_id=9 but this id does not exist in 'categories' of the json file."
    )


def test_load_coco_json_ignore_flag_is_rejected(tmp_path):
    content = coco_content()
    content["annotations"][1]["ignore"] = 1
    json_file = write_json(tmp_path / "c.json", content)
    with pytest.raises(AssertionError) as info:
        load_coco_json(json_file, "imgs")
    assert '"ignore" in COCO json file is not supported.' in str(info.value)

    content["annotations"][1]["ignore"] = 0
    json_file = write_json(tmp_path / "ok.json", content)
    assert len(load_coco_json(json_file, "imgs")) == 3


def test_load_coco_json_duplicate_annotation_ids(tmp_path):
    content = {
        "images": [
            {"id": 1, "file_name": "x.png", "height": 4, "width": 4},
            {"id": 2, "file_name": "y.png", "height": 4, "width": 4},
        ],
        "categories": [{"id": 1, "name": "first"}],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "iscrowd": 0},
            {"id": 10, "image_id": 2, "category_id": 1, "bbox": [1, 1, 2, 2], "iscrowd": 0},
        ],
    }
    json_file = write_json(tmp_path / "dup.json", content)
    with pytest.raises(AssertionError) as info:
        load_coco_json(json_file, "imgs")
    assert "Annotation ids in '{}' are not unique!".format(json_file) in str(info.value)

    # a file whose name says minival is exempt from the check
    minival_file = write_json(tmp_path / "instances_minival.json", content)
    dicts = load_coco_json(minival_file, "imgs")
    assert [len(d["annotations"]) for d in dicts] == [1, 1]
    assert [d["annotations"][0]["bbox"] for d in dicts] == [[0, 0, 1, 1], [1, 1, 2, 2]]


def test_register_coco_instances_registers_lazy_loader_and_metadata(tmp_path, catalog_names):
    name = "nz_coco_registered_ds"
    catalog_names.append(name)
    json_file = str(tmp_path / "later.json")
    image_root = str(tmp_path / "images")

    # the file is not read at registration
    assert name not in DatasetCatalog.list()
    result = register_coco_instances(name, {"my_key": [1, 2]}, json_file, image_root)
    assert result is None
    assert name in DatasetCatalog.list()
    meta = MetadataCatalog.get(name)
    assert meta.json_file == json_file
    assert meta.image_root == image_root
    assert meta.evaluator_type == "coco"
    assert meta.my_key == [1, 2]
    assert meta.get("thing_classes") is None

    # registering the same name again is accepted and keeps one entry
    register_coco_instances(name, {"my_key": [1, 2]}, json_file, image_root)
    assert DatasetCatalog.list().count(name) == 1

    # the loader reads the file when the dataset is asked for
    write_json(json_file, coco_content())
    dicts = DatasetCatalog.get(name)
    assert [d["file_name"] for d in dicts] == [
        os.path.join(image_root, "a.jpg"),
        os.path.join(image_root, "b.jpg"),
        os.path.join(image_root, "c.jpg"),
    ]
    assert [[a["category_id"] for a in d["annotations"]] for d in dicts] == [[0], [1], []]
    assert meta.thing_classes == ["cat", "dog"]
    assert meta.thing_dataset_id_to_contiguous_id == {2: 0, 5: 1}


def test_register_coco_instances_rejects_non_string_arguments():
    with pytest.raises(AssertionError):
        register_coco_instances(5, {}, "a.json", "images")
    with pytest.raises(AssertionError):
        register_coco_instances("nz_coco_never_registered", {}, 5, "images")
    with pytest.raises(AssertionError):
        register_coco_instances("nz_coco_never_registered", {}, "a.json", None)
    assert "nz_coco_never_registered" not in DatasetCatalog.list()


def detection_dicts():
    return [
        {
            "file_name": "first.jpg",
            "image_id": 11,
            "height": 100,
            "width": 200,
            "annotations": [
                {
                    "bbox": [10, 20, 30, 60],
                    "bbox_mode": BoxMode.XYXY_ABS,
                    "category_id": 1,
                    "iscrowd": 1,
                },
                {
                    "bbox": [1, 2, 3, 4],
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "category_id": 0,
                    "segmentation": [[1, 2, 4, 2, 4, 6, 1, 6]],
                    "keypoints": [1.5, 2.5, 2, 3.5, 4.5, 0, 7.5, 8.5, 1],
                },
                {
                    "bbox": [50, 50, 10, 4, 30],
                    "bbox_mode": BoxMode.XYWHA_ABS,
                    "category_id": 0,
                    "iscrowd": 0,
                },
            ],
        },
        {"file_name": "second.jpg", "height": 5, "width": 6},
    ]


def test_convert_to_coco_json_writes_coco_format(tmp_path, catalog_names):
    name = "nz_convert_ds"
    catalog_names.append(name)
    DatasetCatalog.register(name, detection_dicts)
    MetadataCatalog.get(name).set(
        thing_classes=["cat", "dog"], thing_dataset_id_to_contiguous_id={3: 0, 8: 1}
    )
    # a directory that does not exist yet is created
    output_file = str(tmp_path / "sub" / "dir" / "out.json")
    assert convert_to_coco_json(name, output_file) is None
    assert os.path.isfile(output_file)
    assert not os.path.exists(output_file + ".tmp")

    content = read_json(output_file)
    assert sorted(content.keys()) == ["annotations", "categories", "images", "info", "licenses"]
    assert content["licenses"] is None
    assert content["info"]["description"] == (
        "Automatically generated COCO json file for Detectron2."
    )
    assert isinstance(content["info"]["date_created"], str)
    assert content["categories"] == [{"id": 3, "name": "cat"}, {"id": 8, "name": "dog"}]
    # the image without an image_id gets its index
    assert content["images"] == [
        {"id": 11, "width": 200, "height": 100, "file_name": "first.jpg"},
        {"id": 1, "width": 6, "height": 5, "file_name": "second.jpg"},
    ]
    box, poly, rotated = content["annotations"]
    assert box == {
        "id": 1,
        "image_id": 11,
        "bbox": [10.0, 20.0, 20.0, 40.0],
        "area": 800.0,
        "iscrowd": 1,
        "category_id": 8,
    }
    assert poly == {
        "id": 2,
        "image_id": 11,
        "bbox": [1.0, 2.0, 3.0, 4.0],
        "area": 12.0,
        "iscrowd": 0,
        "category_id": 3,
        "keypoints": [1.0, 2.0, 2, 3.0, 4.0, 0, 7.0, 8.0, 1],
        "num_keypoints": 2,
        "segmentation": [[1, 2, 4, 2, 4, 6, 1, 6]],
    }
    assert rotated == {
        "id": 3,
        "image_id": 11,
        "bbox": [50.0, 50.0, 10.0, 4.0, 30.0],
        "area": 40.0,
        "iscrowd": 0,
        "category_id": 3,
    }


def test_convert_to_coco_json_cache_sequence(tmp_path, catalog_names):
    name = "nz_convert_cached_ds"
    catalog_names.append(name)
    DatasetCatalog.register(
        name, lambda: [{"file_name": "only.jpg", "image_id": 4, "height": 2, "width": 3}]
    )
    MetadataCatalog.get(name).set(thing_classes=["thing"])
    output_file = str(tmp_path / "cached.json")

    # an existing file is kept as it is when a cached file is allowed (the default)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write('{"sentinel": 1}')
    convert_to_coco_json(name, output_file)
    assert read_json(output_file) == {"sentinel": 1}
    convert_to_coco_json(name, output_file, allow_cached=True)
    assert read_json(output_file) == {"sentinel": 1}

    # and replaced when it is not
    convert_to_coco_json(name, output_file, allow_cached=False)
    content = read_json(output_file)
    # a dataset without any annotation has no "annotations" entry
    assert sorted(content.keys()) == ["categories", "images", "info", "licenses"]
    assert content["images"] == [{"id": 4, "width": 3, "height": 2, "file_name": "only.jpg"}]
    assert content["categories"] == [{"id": 0, "name": "thing"}]

    # the file written is one the loader reads back
    dicts = load_coco_json(output_file, "root")
    assert dicts == [
        {
            "file_name": os.path.join("root", "only.jpg"),
            "height": 2,
            "width": 3,
            "image_id": 4,
            "annotations": [],
        }
    ]


def test_convert_to_coco_json_rejects_bbox_of_wrong_length(tmp_path, catalog_names):
    name = "nz_convert_bad_bbox_ds"
    catalog_names.append(name)
    DatasetCatalog.register(
        name,
        lambda: [
            {
                "file_name": "only.jpg",
                "image_id": 4,
                "height": 2,
                "width": 3,
                "annotations": [
                    {"bbox": [1, 2, 3], "bbox_mode": BoxMode.XYWH_ABS, "category_id": 0}
                ],
            }
        ],
    )
    MetadataCatalog.get(name).set(thing_classes=["thing"])
    output_file = str(tmp_path / "bad.json")
    with pytest.raises(ValueError) as info:
        convert_to_coco_json(name, output_file)
    assert str(info.value) == "bbox has to has length 4 or 5. Got [1, 2, 3]."
    assert not os.path.exists(output_file)


def touch(path):
    with open(str(path), "wb") as f:
        f.write(b"")


def test_load_sem_seg_pairs_files_by_name(tmp_path):
    gt_root = tmp_path / "gt"
    image_root = tmp_path / "img"
    gt_root.mkdir()
    image_root.mkdir()
    for stem in ["b", "a", "c"]:
        touch(gt_root / (stem + ".png"))
        touch(image_root / (stem + ".jpg"))
    # files of other extensions are not taken
    touch(gt_root / "a.txt")
    touch(image_root / "a.bmp")

    dicts = load_sem_seg(str(gt_root), str(image_root))
    assert dicts == [
        {
            "file_name": os.path.join(str(image_root), stem + ".jpg"),
            "sem_seg_file_name": os.path.join(str(gt_root), stem + ".png"),
        }
        for stem in ["a", "b", "c"]
    ]


def test_load_sem_seg_uses_intersection_and_given_extensions(tmp_path):
    gt_root = tmp_path / "gt"
    image_root = tmp_path / "img"
    gt_root.mkdir()
    image_root.mkdir()
    for stem in ["z", "m"]:
        touch(gt_root / (stem + ".tif"))
    for stem in ["m", "q", "z", "k"]:
        touch(image_root / (stem + ".bmp"))

    dicts = load_sem_seg(str(gt_root), str(image_root), gt_ext="tif", image_ext="bmp")
    assert dicts == [
        {
            "file_name": os.path.join(str(image_root), stem + ".bmp"),
            "sem_seg_file_name": os.path.join(str(gt_root), stem + ".tif"),
        }
        for stem in ["m", "z"]
    ]
    # with the default extensions nothing of these directories is an annotation
    with pytest.raises(AssertionError) as info:
        load_sem_seg(str(gt_root), str(image_root))
    assert "No annotations found in {}.".format(str(gt_root)) in str(info.value)


def test_load_sem_seg_without_annotations_is_rejected(tmp_path):
    gt_root = tmp_path / "gt"
    image_root = tmp_path / "img"
    gt_root.mkdir()
    image_root.mkdir()
    touch(image_root / "a.jpg")
    with pytest.raises(AssertionError) as info:
        load_sem_seg(str(gt_root), str(image_root))
    assert "No annotations found in {}.".format(str(gt_root)) in str(info.value)
