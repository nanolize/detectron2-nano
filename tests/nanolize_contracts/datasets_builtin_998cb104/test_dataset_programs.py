import json
import os
import runpy
import sys

import numpy as np
import pytest
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances, register_lvis_instances


def run_program(module, argv):
    old_argv = sys.argv
    sys.argv = list(argv)
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    finally:
        sys.argv = old_argv


@pytest.fixture
def catalog_names():
    names = []
    yield names
    for name in names:
        if name in DatasetCatalog:
            DatasetCatalog.pop(name)
        MetadataCatalog.pop(name, None)


def write_json(path, obj):
    with open(str(path), "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return str(path)


def write_image(path, height, width):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 1] = 200
    Image.fromarray(image).save(str(path))


CITYSCAPES = "detectron2.data.datasets.cityscapes"


def test_cityscapes_program_rejects_unknown_type(capsys):
    with pytest.raises(SystemExit) as info:
        run_program(CITYSCAPES, ["cityscapes.py", "images", "gt", "--type", "panoptic"])
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "--type" in err
    assert "panoptic" in err
    assert "instance" in err
    assert "semantic" in err


def test_cityscapes_program_requires_both_directories(capsys):
    with pytest.raises(SystemExit) as info:
        run_program(CITYSCAPES, ["cityscapes.py", "--type", "semantic"])
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "image_dir" in err
    assert "gt_dir" in err

    with pytest.raises(SystemExit) as info:
        run_program(CITYSCAPES, ["cityscapes.py", "images", "--type", "instance"])
    assert info.value.code == 2
    err = capsys.readouterr().err
    assert "gt_dir" in err


def test_cityscapes_program_help_names_type_option(capsys):
    with pytest.raises(SystemExit) as info:
        run_program(CITYSCAPES, ["cityscapes.py", "--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert "--type" in out
    assert "instance" in out
    assert "semantic" in out
    assert "image_dir" in out
    assert "gt_dir" in out


def test_coco_program_draws_every_image(tmp_path, monkeypatch, catalog_names):
    name = "nz_program_coco_ds"
    catalog_names.append(name)
    image_root = tmp_path / "images"
    image_root.mkdir()
    write_image(image_root / "a.png", 24, 32)
    write_image(image_root / "b.png", 16, 20)
    json_file = write_json(
        tmp_path / "instances.json",
        {
            "images": [
                {"id": 1, "file_name": "a.png", "height": 24, "width": 32},
                {"id": 2, "file_name": "b.png", "height": 16, "width": 20},
            ],
            "categories": [{"id": 1, "name": "cat"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [4, 4, 10, 8],
                    "iscrowd": 0,
                    "segmentation": [[4, 4, 14, 4, 14, 12, 4, 12]],
                }
            ],
        },
    )
    register_coco_instances(name, {}, json_file, str(image_root))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    run_program(
        "detectron2.data.datasets.coco", ["coco.py", json_file, str(image_root), name]
    )

    out_dir = work / "coco-data-vis"
    assert sorted(os.listdir(str(out_dir))) == ["a.png", "b.png"]
    with Image.open(str(out_dir / "a.png")) as drawn:
        assert drawn.size == (32, 24)
    with Image.open(str(out_dir / "b.png")) as drawn:
        assert drawn.size == (20, 16)
    # loading through the program filled in the classes of the named dataset
    assert MetadataCatalog.get(name).thing_classes == ["cat"]


def test_coco_program_requires_registered_dataset_name(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    json_file = write_json(tmp_path / "instances.json", {"images": [], "categories": []})
    with pytest.raises(AssertionError):
        run_program(
            "detectron2.data.datasets.coco",
            ["coco.py", json_file, str(tmp_path), "nz_program_not_registered"],
        )
    assert os.listdir(str(work)) == []


def test_lvis_program_draws_up_to_the_limit(tmp_path, monkeypatch, catalog_names):
    name = "nz_program_lvis_v1_ds"
    catalog_names.append(name)
    image_root = tmp_path / "coco"
    (image_root / "val2017").mkdir(parents=True)
    for stem in ["000000000001", "000000000002", "000000000003"]:
        write_image(image_root / "val2017" / (stem + ".png"), 12, 18)
    json_file = write_json(
        tmp_path / "lvis.json",
        {
            "images": [
                {
                    "id": i,
                    "height": 12,
                    "width": 18,
                    "coco_url": "http://images.cocodataset.org/val2017/00000000000%d.png" % i,
                }
                for i in (3, 1, 2)
            ],
            "categories": [{"id": 1, "name": "aerosol_can", "synonyms": ["aerosol_can"]}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [2, 2, 8, 6],
                    "area": 48,
                    "segmentation": [[2, 2, 10, 2, 10, 8, 2, 8]],
                }
            ],
        },
    )
    root_argument = str(image_root) + os.sep
    register_lvis_instances(name, {}, json_file, root_argument)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    run_program(
        "detectron2.data.datasets.lvis", ["lvis.py", json_file, root_argument, name, "2"]
    )

    # the first two images by id, and no more
    out_dir = work / "lvis-data-vis"
    assert sorted(os.listdir(str(out_dir))) == ["000000000001.png", "000000000002.png"]
    with Image.open(str(out_dir / "000000000001.png")) as drawn:
        assert drawn.size == (18, 12)
    assert len(MetadataCatalog.get(name).thing_classes) == 1203
