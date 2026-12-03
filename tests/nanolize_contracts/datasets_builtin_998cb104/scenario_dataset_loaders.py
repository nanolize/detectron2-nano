import json
import os

from detectron2.data.datasets import (
    get_lvis_instances_meta,
    load_coco_json,
    load_lvis_json,
    load_sem_seg,
    load_voc_instances,
)


def write_json(path, obj):
    with open(str(path), "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return str(path)


def plain(annotation):
    result = dict(annotation)
    result["bbox_mode"] = int(result["bbox_mode"])
    return sorted(result.items())


def scenario_lvis_meta_name_without_version():
    return get_lvis_instances_meta("lvis_train")


def scenario_lvis_meta_v1_name_that_is_also_cocofied():
    meta = get_lvis_instances_meta("lvis_v1_train_cocofied")
    return sorted(meta.keys()), len(meta["thing_classes"]), meta["thing_classes"][-3:]


def scenario_lvis_meta_v0_5_first_and_last_classes():
    classes = get_lvis_instances_meta("lvis_v0.5_val")["thing_classes"]
    return len(classes), classes[:5], classes[-5:]


def scenario_lvis_meta_v1_image_counts_of_last_classes():
    meta = get_lvis_instances_meta("my_v1_dataset")
    return meta["thing_classes"][-4:], meta["class_image_count"][-4:]


def scenario_coco_json_keypoints_without_segmentation(tmp_path):
    json_file = write_json(
        tmp_path / "k.json",
        {
            "images": [{"id": 1, "file_name": "p.jpg", "height": 9, "width": 9}],
            "categories": [{"id": 1, "name": "person"}],
            "annotations": [
                {
                    "id": 5,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [0.5, 1.5, 3, 4],
                    "iscrowd": 0,
                    "num_keypoints": 2,
                    "keypoints": [0, 0, 0, 3, 4, 1, 5, 6, 2],
                }
            ],
        },
    )
    dicts = load_coco_json(json_file, "")
    return [(d["file_name"], d["image_id"], [plain(a) for a in d["annotations"]]) for d in dicts]


def scenario_coco_json_polygon_with_odd_number_of_coordinates(tmp_path):
    json_file = write_json(
        tmp_path / "odd.json",
        {
            "images": [{"id": 1, "file_name": "p.jpg", "height": 9, "width": 9}],
            "categories": [{"id": 1, "name": "thing"}],
            "annotations": [
                {
                    "id": 5,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [0, 0, 3, 3],
                    "iscrowd": 0,
                    "segmentation": [[0, 0, 3, 0, 3, 3, 0], [0, 0, 3, 0, 3, 3]],
                }
            ],
        },
    )
    dicts = load_coco_json(json_file, "")
    return [[plain(a) for a in d["annotations"]] for d in dicts]


def scenario_coco_json_annotation_without_bbox_or_iscrowd(tmp_path):
    json_file = write_json(
        tmp_path / "bare.json",
        {
            "images": [{"id": 1, "file_name": "p.jpg", "height": 9, "width": 9}],
            "categories": [{"id": 1, "name": "thing"}],
            "annotations": [{"id": 5, "image_id": 1, "category_id": 1}],
        },
    )
    dicts = load_coco_json(json_file, "")
    return [[plain(a) for a in d["annotations"]] for d in dicts]


def scenario_lvis_json_image_without_category_id_lists(tmp_path):
    json_file = write_json(
        tmp_path / "lvis.json",
        {
            "images": [
                {
                    "id": 1,
                    "height": 4,
                    "width": 5,
                    "coco_url": "http://images.cocodataset.org/test2017/000000000001.jpg",
                }
            ],
            "categories": [{"id": 1, "name": "a", "synonyms": ["a"]}],
            "annotations": [],
        },
    )
    dicts = load_lvis_json(json_file, "")
    return [sorted(d.items()) for d in dicts]


def scenario_sem_seg_relative_roots_and_same_extension(tmp_path):
    old = os.getcwd()
    os.chdir(str(tmp_path))
    try:
        os.mkdir("gt")
        os.mkdir("img")
        for name in ["2.png", "10.png", "1.png"]:
            for folder in ["gt", "img"]:
                with open(os.path.join(folder, name), "wb") as f:
                    f.write(b"")
        dicts = load_sem_seg("gt", "img", image_ext="png")
    finally:
        os.chdir(old)
    return [sorted(d.items()) for d in dicts]


def scenario_voc_box_starting_at_zero(tmp_path):
    root = tmp_path / "VOC"
    (root / "ImageSets" / "Main").mkdir(parents=True)
    (root / "Annotations").mkdir()
    with open(str(root / "ImageSets" / "Main" / "val.txt"), "w", encoding="utf-8") as f:
        f.write("x1\nx2\n")
    xml = (
        "<annotation><size><width>3</width><height>2</height></size><object><name>b</name>"
        "<bndbox><xmin>0</xmin><ymin>0</ymin><xmax>3</xmax><ymax>2</ymax></bndbox></object>"
        "</annotation>"
    )
    for stem in ["x1", "x2"]:
        with open(str(root / "Annotations" / (stem + ".xml")), "w", encoding="utf-8") as f:
            f.write(xml)
    dicts = load_voc_instances(str(root), "val", ["a", "b"])
    return [
        (str(d["image_id"]), d["height"], d["width"], [plain(a) for a in d["annotations"]])
        for d in dicts
    ]
