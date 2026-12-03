"""Tests of the program datasets/prepare_panoptic_fpn.py, run as a user runs it.

The program fetches annotations/panoptic_val2017_100.json only when that file is not there yet,
so every test puts it in place and nothing is downloaded.
"""
import json
import os
import re
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROGRAM = Path(__file__).resolve().parents[3] / "datasets" / "prepare_panoptic_fpn.py"

# The category ids of COCO's panoptic annotations.
STUFF_IDS = [
    92, 93, 95, 100, 107, 109, 112, 118, 119, 122, 125, 128, 130, 133, 138, 141, 144, 145, 147,
    148, 149, 151, 154, 155, 156, 159, 161, 166, 168, 171, 175, 176, 177, 178, 180, 181, 184, 185,
    186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200,
]
THING_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
]


def run_program():
    saved = sys.argv
    sys.argv = [str(PROGRAM)]
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = saved


def write_json(path, obj):
    with open(str(path), "w", encoding="utf-8") as f:
        json.dump(obj, f)


def write_panoptic_png(path, segment_ids):
    """Write a panoptic PNG: a pixel of segment id s is the color (s % 256, s // 256 % 256, ...)."""
    ids = np.array(segment_ids, dtype=np.int64)
    rgb = np.stack([ids % 256, ids // 256 % 256, ids // 65536 % 256], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(str(path))


def read_png(path):
    with Image.open(str(path)) as img:
        return np.array(img)


def names(directory):
    return sorted(p.name for p in directory.iterdir())


def make_coco(root, val=(), train=(), val100=()):
    """Lay out root/coco. val and train are lists of (file name, segment ids, segments_info)."""
    coco = root / "coco"
    (coco / "annotations").mkdir(parents=True)
    for split, entries in (("val2017", val), ("train2017", train)):
        (coco / "panoptic_{}".format(split)).mkdir()
        annotations = []
        for file_name, segment_ids, segments in entries:
            write_panoptic_png(coco / "panoptic_{}".format(split) / file_name, segment_ids)
            annotations.append({"file_name": file_name, "segments_info": segments})
        write_json(
            coco / "annotations" / "panoptic_{}.json".format(split), {"annotations": annotations}
        )
    write_json(
        coco / "annotations" / "panoptic_val2017_100.json",
        {"images": [{"file_name": name} for name in val100]},
    )
    return coco


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("DETECTRON2_DATASETS", str(tmp_path))
    return tmp_path


def test_things_become_0_stuff_contiguous_ids_and_unlabeled_255(root):
    val_ids = [
        [0, 0, 7, 7],
        [300, 300, 7, 70000],
        [300, 9, 9, 70000],
    ]
    val_segments = [
        {"id": 7, "category_id": 1},  # person, a thing
        {"id": 300, "category_id": 92},  # the first stuff category
        {"id": 9, "category_id": 200},  # the last stuff category
        {"id": 70000, "category_id": 90},  # the last thing category
    ]
    train_ids = [[5, 6], [6, 1234567]]
    train_segments = [
        {"id": 5, "category_id": 93},
        {"id": 6, "category_id": 17},
        {"id": 1234567, "category_id": 119},
    ]
    coco = make_coco(
        root,
        val=[("000000000139.png", val_ids, val_segments)],
        train=[("000000000009.png", train_ids, train_segments)],
    )

    run_program()

    out_val = read_png(coco / "panoptic_stuff_val2017" / "000000000139.png")
    assert out_val.dtype == np.uint8
    assert out_val.shape == (3, 4)
    assert out_val.tolist() == [
        [255, 255, 0, 0],
        [1, 1, 0, 0],
        [1, 53, 53, 0],
    ]
    out_train = read_png(coco / "panoptic_stuff_train2017" / "000000000009.png")
    assert out_train.dtype == np.uint8
    assert out_train.shape == (2, 2)
    assert out_train.tolist() == [[2, 0], [0, 9]]
    assert names(coco / "panoptic_stuff_val2017") == ["000000000139.png"]
    assert names(coco / "panoptic_stuff_train2017") == ["000000000009.png"]
    # the panoptic annotations are left as they were
    assert names(coco / "panoptic_val2017") == ["000000000139.png"]
    assert read_png(coco / "panoptic_val2017" / "000000000139.png")[1, 3].tolist() == [112, 17, 1]


def test_every_stuff_category_gets_its_position_and_every_thing_category_zero(root):
    stuff_row = [1000 + i for i in range(len(STUFF_IDS))]
    stuff_segments = [
        {"id": 1000 + i, "category_id": cat_id} for i, cat_id in enumerate(STUFF_IDS)
    ]
    thing_row = [2000 + i for i in range(len(THING_IDS))]
    thing_segments = [
        {"id": 2000 + i, "category_id": cat_id} for i, cat_id in enumerate(THING_IDS)
    ]
    coco = make_coco(
        root,
        val=[
            ("stuff.png", [stuff_row], stuff_segments),
            ("things.png", [thing_row], thing_segments),
        ],
    )

    run_program()

    stuff = read_png(coco / "panoptic_stuff_val2017" / "stuff.png")
    things = read_png(coco / "panoptic_stuff_val2017" / "things.png")
    assert stuff.shape == (1, 53)
    assert stuff.tolist() == [list(range(1, 54))]
    assert things.shape == (1, 80)
    assert things.tolist() == [[0] * 80]


def test_pixels_without_a_segment_and_segments_of_category_zero_are_255(root):
    ids = [[0, 40, 41], [42, 42, 0]]
    segments = [
        {"id": 40, "category_id": 0},  # category 0 is unlabeled
        {"id": 41, "category_id": 100},
        # the pixels of id 42 belong to no listed segment
    ]
    coco = make_coco(root, val=[("u.png", ids, segments)])

    run_program()

    out = read_png(coco / "panoptic_stuff_val2017" / "u.png")
    assert out.tolist() == [[255, 255, 4], [255, 255, 255]]


def test_image_without_segments_is_all_255(root):
    coco = make_coco(root, train=[("blank.png", [[0, 0, 0], [0, 0, 0]], [])])

    run_program()

    out = read_png(coco / "panoptic_stuff_train2017" / "blank.png")
    assert out.dtype == np.uint8
    assert out.tolist() == [[255, 255, 255], [255, 255, 255]]


def test_empty_annotation_lists_give_empty_directories(root):
    coco = make_coco(root)

    run_program()

    assert names(coco) == [
        "annotations",
        "panoptic_stuff_train2017",
        "panoptic_stuff_val2017",
        "panoptic_stuff_val2017_100",
        "panoptic_train2017",
        "panoptic_val2017",
        "panoptic_val2017_100",
    ]
    for name in (
        "panoptic_stuff_train2017",
        "panoptic_stuff_val2017",
        "panoptic_stuff_val2017_100",
        "panoptic_val2017_100",
    ):
        assert (coco / name).is_dir()
        assert names(coco / name) == []


def test_val100_directories_hold_relative_links_to_the_full_directories(root):
    seg = [{"id": 3, "category_id": 133}]
    coco = make_coco(
        root,
        val=[
            ("000000000001.png", [[3, 0]], seg),
            ("000000000002.png", [[0, 3]], seg),
            ("000000000003.png", [[3, 3]], seg),
        ],
        # the list names the images, as .jpg files; the links are to the .png annotations
        val100=["000000000001.jpg", "000000000003.jpg"],
    )

    run_program()

    for full, small in (
        ("panoptic_val2017", "panoptic_val2017_100"),
        ("panoptic_stuff_val2017", "panoptic_stuff_val2017_100"),
    ):
        assert names(coco / small) == ["000000000001.png", "000000000003.png"]
        for name in ("000000000001.png", "000000000003.png"):
            link = coco / small / name
            assert link.is_symlink()
            assert os.readlink(str(link)) == os.path.join("..", full, name)
            assert link.resolve() == (coco / full / name).resolve()
    # the links give the files of the full directories
    linked = read_png(coco / "panoptic_stuff_val2017_100" / "000000000003.png")
    assert linked.tolist() == [[14, 14]]
    linked = read_png(coco / "panoptic_stuff_val2017_100" / "000000000001.png")
    assert linked.tolist() == [[14, 255]]
    assert read_png(coco / "panoptic_val2017_100" / "000000000001.png").tolist() == [
        [[3, 0, 0], [0, 0, 0]]
    ]


def test_progress_messages(root, capsys):
    coco = make_coco(root, val=[("a.png", [[1]], [{"id": 1, "category_id": 1}])])

    run_program()

    base = os.path.join(str(root), "coco")
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6
    assert lines[0] == "Start writing to {} ...".format(os.path.join(base, "panoptic_stuff_val2017"))
    assert re.fullmatch(r"Finished\. time: \d+\.\d\ds", lines[1])
    assert lines[2] == "Start writing to {} ...".format(
        os.path.join(base, "panoptic_stuff_train2017")
    )
    assert re.fullmatch(r"Finished\. time: \d+\.\d\ds", lines[3])
    assert lines[4] == "Creating {} ...".format(os.path.join(base, "panoptic_val2017_100"))
    assert lines[5] == "Creating {} ...".format(os.path.join(base, "panoptic_stuff_val2017_100"))
    assert read_png(coco / "panoptic_stuff_val2017" / "a.png").tolist() == [[0]]


def test_segment_of_an_unknown_category_is_an_error(root):
    # 12 is no category id of COCO
    coco = make_coco(root, val=[("bad.png", [[1, 2]], [{"id": 1, "category_id": 12}])])

    with pytest.raises(KeyError):
        run_program()

    assert not (coco / "panoptic_stuff_train2017").exists()
    assert not (coco / "panoptic_val2017_100").exists()


def test_missing_train_json_fails_after_val_was_converted(root):
    coco = make_coco(root, val=[("v.png", [[8, 0]], [{"id": 8, "category_id": 95}])])
    (coco / "annotations" / "panoptic_train2017.json").unlink()

    with pytest.raises(FileNotFoundError):
        run_program()

    assert read_png(coco / "panoptic_stuff_val2017" / "v.png").tolist() == [[3, 255]]
    assert not (coco / "panoptic_val2017_100").exists()


def test_second_run_converts_again_and_then_fails_on_the_existing_links(root):
    coco = make_coco(
        root,
        val=[("000000000005.png", [[4, 4, 0]], [{"id": 4, "category_id": 107}])],
        val100=["000000000005.jpg"],
    )

    run_program()
    out = coco / "panoptic_stuff_val2017" / "000000000005.png"
    assert read_png(out).tolist() == [[5, 5, 255]]

    # the annotation changes; a second run writes the semantic file again, and stops where
    # the link of the first run is in its way
    write_panoptic_png(coco / "panoptic_val2017" / "000000000005.png", [[0, 4, 4]])
    with pytest.raises(FileExistsError):
        run_program()

    assert read_png(out).tolist() == [[255, 5, 5]]
    link = coco / "panoptic_stuff_val2017_100" / "000000000005.png"
    assert link.is_symlink()
    assert read_png(link).tolist() == [[255, 5, 5]]

    # without links in the way the run repeats
    (coco / "panoptic_val2017_100" / "000000000005.png").unlink()
    link.unlink()
    run_program()
    assert names(coco / "panoptic_val2017_100") == ["000000000005.png"]
    assert names(coco / "panoptic_stuff_val2017_100") == ["000000000005.png"]
    assert read_png(link).tolist() == [[255, 5, 5]]


def test_without_the_variable_the_datasets_directory_of_the_working_directory_is_used(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("DETECTRON2_DATASETS", raising=False)
    monkeypatch.chdir(tmp_path)
    coco = make_coco(
        tmp_path / "datasets",
        train=[("t.png", [[2, 2], [0, 6]], [{"id": 2, "category_id": 199}, {"id": 6, "category_id": 3}])],
    )

    run_program()

    assert read_png(coco / "panoptic_stuff_train2017" / "t.png").tolist() == [[52, 52], [255, 0]]
    assert names(tmp_path) == ["datasets"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Start writing to {} ...".format(
        os.path.join("datasets", "coco", "panoptic_stuff_val2017")
    )
    assert lines[-1] == "Creating {} ...".format(
        os.path.join("datasets", "coco", "panoptic_stuff_val2017_100")
    )
