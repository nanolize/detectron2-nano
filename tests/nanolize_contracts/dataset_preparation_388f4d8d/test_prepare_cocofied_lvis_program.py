"""Tests of the program datasets/prepare_cocofied_lvis.py, run as a user runs it."""
import copy
import json
import os
import runpy
import sys
from pathlib import Path

import pytest

PROGRAM = Path(__file__).resolve().parents[3] / "datasets" / "prepare_cocofied_lvis.py"
SPLITS = ("lvis_v0.5_train", "lvis_v0.5_val")

# The synsets of the COCO categories and their (incontiguous) COCO category ids.
SYNSET_TO_COCO_ID = {
    "person.n.01": 1, "bicycle.n.01": 2, "car.n.01": 3, "motorcycle.n.01": 4,
    "airplane.n.01": 5, "bus.n.01": 6, "train.n.01": 7, "truck.n.01": 8, "boat.n.01": 9,
    "traffic_light.n.01": 10, "fireplug.n.01": 11, "stop_sign.n.01": 13,
    "parking_meter.n.01": 14, "bench.n.01": 15, "bird.n.01": 16, "cat.n.01": 17,
    "dog.n.01": 18, "horse.n.01": 19, "sheep.n.01": 20, "beef.n.01": 21,
    "elephant.n.01": 22, "bear.n.01": 23, "zebra.n.01": 24, "giraffe.n.01": 25,
    "backpack.n.01": 27, "umbrella.n.01": 28, "bag.n.04": 31, "necktie.n.01": 32,
    "bag.n.06": 33, "frisbee.n.01": 34, "ski.n.01": 35, "snowboard.n.01": 36,
    "ball.n.06": 37, "kite.n.03": 38, "baseball_bat.n.01": 39, "baseball_glove.n.01": 40,
    "skateboard.n.01": 41, "surfboard.n.01": 42, "tennis_racket.n.01": 43,
    "bottle.n.01": 44, "wineglass.n.01": 46, "cup.n.01": 47, "fork.n.01": 48,
    "knife.n.01": 49, "spoon.n.01": 50, "bowl.n.03": 51, "banana.n.02": 52,
    "apple.n.01": 53, "sandwich.n.01": 54, "orange.n.01": 55, "broccoli.n.01": 56,
    "carrot.n.01": 57, "frank.n.02": 58, "pizza.n.01": 59, "doughnut.n.02": 60,
    "cake.n.03": 61, "chair.n.01": 62, "sofa.n.01": 63, "pot.n.04": 64, "bed.n.01": 65,
    "dining_table.n.01": 67, "toilet.n.02": 70, "television_receiver.n.01": 72,
    "laptop.n.01": 73, "mouse.n.04": 74, "remote_control.n.01": 75,
    "computer_keyboard.n.01": 76, "cellular_telephone.n.01": 77, "microwave.n.02": 78,
    "oven.n.01": 79, "toaster.n.02": 80, "sink.n.01": 81,
    "electric_refrigerator.n.01": 82, "book.n.01": 84, "clock.n.01": 85, "vase.n.01": 86,
    "scissors.n.01": 87, "teddy.n.01": 88, "hand_blower.n.01": 89, "toothbrush.n.01": 90,
}


def run_program():
    saved = sys.argv
    sys.argv = [str(PROGRAM)]
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = saved


def empty_lvis():
    return {"images": [], "categories": [], "annotations": []}


def write_json(path, obj):
    with open(str(path), "w", encoding="utf-8") as f:
        json.dump(obj, f)


def read_json(path):
    with open(str(path), "r", encoding="utf-8") as f:
        return json.load(f)


def image(image_id, not_exhaustive=(), neg=()):
    return {
        "id": image_id,
        "file_name": "{:012d}.jpg".format(image_id),
        "not_exhaustive_category_ids": list(not_exhaustive),
        "neg_category_ids": list(neg),
    }


@pytest.fixture
def lvis_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DETECTRON2_DATASETS", str(tmp_path))
    directory = tmp_path / "lvis"
    directory.mkdir()
    return directory


def write_splits(directory, train=None, val=None):
    write_json(directory / "lvis_v0.5_train.json", empty_lvis() if train is None else train)
    write_json(directory / "lvis_v0.5_val.json", empty_lvis() if val is None else val)


def test_annotations_images_and_categories_are_mapped_to_coco(lvis_dir):
    train = {
        "info": {"description": "tiny", "version": "0.5"},
        "licenses": [{"id": 1, "name": "cc"}],
        "images": [
            image(10, not_exhaustive=[7, 3], neg=[5, 9, 3]),
            image(11),
        ],
        "categories": [
            {"id": 3, "synset": "person.n.01", "name": "person", "frequency": "f"},
            {"id": 5, "synset": "aerosol.n.02", "name": "aerosol_can", "frequency": "c"},
            {"id": 7, "synset": "toothbrush.n.01", "name": "toothbrush", "frequency": "f"},
            {"id": 9, "synset": "zebra.n.01", "name": "zebra", "frequency": "f"},
            {"id": 12, "synset": "cat.n.01", "name": "cat", "frequency": "f"},
            {"id": 20, "synset": "stop_sign.n.01", "name": "stop_sign", "frequency": "f"},
        ],
        "annotations": [
            {"id": 100, "image_id": 10, "category_id": 5, "bbox": [0, 0, 1, 1], "area": 1.0},
            {"id": 101, "image_id": 10, "category_id": 7, "bbox": [1, 2, 3, 4], "area": 12.0,
             "segmentation": [[1.0, 2.0, 4.0, 2.0, 4.0, 6.0]]},
            {"id": 102, "image_id": 11, "category_id": 3, "bbox": [5, 5, 2, 2], "area": 4.0},
            {"id": 103, "image_id": 11, "category_id": 5, "bbox": [0, 0, 2, 2], "area": 4.0},
            {"id": 104, "image_id": 11, "category_id": 7, "bbox": [6, 6, 1, 1], "area": 1.0},
        ],
    }
    write_splits(lvis_dir, train=train)
    original = copy.deepcopy(train)

    run_program()

    out = read_json(lvis_dir / "lvis_v0.5_train_cocofied.json")
    assert out == {
        "info": {"description": "tiny", "version": "0.5"},
        "licenses": [{"id": 1, "name": "cc"}],
        "images": [
            {
                "id": 10,
                "file_name": "000000000010.jpg",
                "not_exhaustive_category_ids": [90, 1],
                "neg_category_ids": [24, 1],
            },
            {
                "id": 11,
                "file_name": "000000000011.jpg",
                "not_exhaustive_category_ids": [],
                "neg_category_ids": [],
            },
        ],
        "categories": [
            {"id": 1, "synset": "person.n.01", "name": "person", "frequency": "f"},
            {"id": 90, "synset": "toothbrush.n.01", "name": "toothbrush", "frequency": "f"},
            {"id": 24, "synset": "zebra.n.01", "name": "zebra", "frequency": "f"},
        ],
        "annotations": [
            {"id": 1, "image_id": 10, "category_id": 90, "bbox": [1, 2, 3, 4], "area": 12.0,
             "segmentation": [[1.0, 2.0, 4.0, 2.0, 4.0, 6.0]]},
            {"id": 2, "image_id": 11, "category_id": 1, "bbox": [5, 5, 2, 2], "area": 4.0},
            {"id": 3, "image_id": 11, "category_id": 90, "bbox": [6, 6, 1, 1], "area": 1.0},
        ],
    }
    # the LVIS file itself is not changed
    assert read_json(lvis_dir / "lvis_v0.5_train.json") == original


def test_all_eighty_coco_synsets_get_their_coco_category_ids(lvis_dir):
    synsets = list(SYNSET_TO_COCO_ID)
    # LVIS ids that differ from the COCO ids, given in reverse order
    categories = [
        {"id": 1000 + i, "synset": synset, "name": synset.split(".")[0]}
        for i, synset in reversed(list(enumerate(synsets)))
    ]
    annotations = [
        {"id": 5000 + i, "image_id": 1, "category_id": cat["id"]}
        for i, cat in enumerate(categories)
    ]
    write_splits(
        lvis_dir,
        val={"images": [image(1)], "categories": categories, "annotations": annotations},
    )

    run_program()

    out = read_json(lvis_dir / "lvis_v0.5_val_cocofied.json")
    expected_ids = [SYNSET_TO_COCO_ID[cat["synset"]] for cat in categories]
    assert [cat["id"] for cat in out["categories"]] == expected_ids
    assert [cat["synset"] for cat in out["categories"]] == [c["synset"] for c in categories]
    assert [cat["name"] for cat in out["categories"]] == [c["name"] for c in categories]
    assert [ann["category_id"] for ann in out["annotations"]] == expected_ids
    assert [ann["id"] for ann in out["annotations"]] == list(range(1, 81))
    assert len(out["categories"]) == 80


def test_coco_category_without_any_use_is_dropped_and_one_only_named_by_an_image_is_kept(
    lvis_dir,
):
    categories = [
        {"id": 1, "synset": "dog.n.01", "name": "dog"},  # never used
        {"id": 2, "synset": "horse.n.01", "name": "horse"},  # only a negative of an image
        {"id": 3, "synset": "sheep.n.01", "name": "sheep"},  # only not exhaustive
        {"id": 4, "synset": "bear.n.01", "name": "bear"},  # only an annotation
        {"id": 5, "synset": "abacus.n.01", "name": "abacus"},  # used, but not a COCO category
    ]
    train = {
        "images": [image(1, not_exhaustive=[3, 5], neg=[2, 5])],
        "categories": categories,
        "annotations": [
            {"id": 9, "image_id": 1, "category_id": 4},
            {"id": 8, "image_id": 1, "category_id": 5},
        ],
    }
    write_splits(lvis_dir, train=train)

    run_program()

    out = read_json(lvis_dir / "lvis_v0.5_train_cocofied.json")
    assert out["categories"] == [
        {"id": 19, "synset": "horse.n.01", "name": "horse"},
        {"id": 20, "synset": "sheep.n.01", "name": "sheep"},
        {"id": 23, "synset": "bear.n.01", "name": "bear"},
    ]
    assert out["images"] == [
        {
            "id": 1,
            "file_name": "000000000001.jpg",
            "not_exhaustive_category_ids": [20],
            "neg_category_ids": [19],
        }
    ]
    assert out["annotations"] == [{"id": 1, "image_id": 1, "category_id": 23}]


def test_empty_dataset_gives_empty_lists(lvis_dir):
    write_splits(lvis_dir)

    run_program()

    for split in SPLITS:
        out = read_json(lvis_dir / "{}_cocofied.json".format(split))
        assert out == {"images": [], "categories": [], "annotations": []}


def test_dataset_without_any_coco_category_keeps_images_only(lvis_dir):
    val = {
        "images": [image(4, not_exhaustive=[1], neg=[2])],
        "categories": [
            {"id": 1, "synset": "abacus.n.01", "name": "abacus"},
            {"id": 2, "synset": "acorn.n.01", "name": "acorn"},
        ],
        "annotations": [
            {"id": 1, "image_id": 4, "category_id": 1},
            {"id": 2, "image_id": 4, "category_id": 2},
        ],
    }
    write_splits(lvis_dir, val=val)

    run_program()

    assert read_json(lvis_dir / "lvis_v0.5_val_cocofied.json") == {
        "images": [
            {
                "id": 4,
                "file_name": "000000000004.jpg",
                "not_exhaustive_category_ids": [],
                "neg_category_ids": [],
            }
        ],
        "categories": [],
        "annotations": [],
    }


def test_annotation_ids_are_renumbered_from_one_in_each_split(lvis_dir):
    categories = [{"id": 6, "synset": "cup.n.01", "name": "cup"}]
    train = {
        "images": [image(1)],
        "categories": categories,
        "annotations": [
            {"id": 70, "image_id": 1, "category_id": 6},
            {"id": 70, "image_id": 1, "category_id": 6},
            {"id": 3, "image_id": 1, "category_id": 6},
        ],
    }
    val = {
        "images": [image(2)],
        "categories": categories,
        "annotations": [
            {"id": 900, "image_id": 2, "category_id": 6},
            {"id": 901, "image_id": 2, "category_id": 6},
        ],
    }
    write_splits(lvis_dir, train=train, val=val)

    run_program()

    out_train = read_json(lvis_dir / "lvis_v0.5_train_cocofied.json")
    out_val = read_json(lvis_dir / "lvis_v0.5_val_cocofied.json")
    assert out_train["annotations"] == [
        {"id": 1, "image_id": 1, "category_id": 47},
        {"id": 2, "image_id": 1, "category_id": 47},
        {"id": 3, "image_id": 1, "category_id": 47},
    ]
    assert out_val["annotations"] == [
        {"id": 1, "image_id": 2, "category_id": 47},
        {"id": 2, "image_id": 2, "category_id": 47},
    ]
    assert out_train["categories"] == [{"id": 47, "synset": "cup.n.01", "name": "cup"}]
    assert out_val["categories"] == [{"id": 47, "synset": "cup.n.01", "name": "cup"}]


def test_progress_messages_name_the_input_and_the_output_file(lvis_dir, capsys):
    write_splits(lvis_dir)

    run_program()

    directory = os.path.join(os.environ["DETECTRON2_DATASETS"], "lvis")
    lines = []
    for split in SPLITS:
        lines.append("Start COCOfing {}.".format(split))
        lines.append(
            "{} is COCOfied and stored in {}.".format(
                os.path.join(directory, split + ".json"),
                os.path.join(directory, split + "_cocofied.json"),
            )
        )
    assert capsys.readouterr().out == "\n".join(lines) + "\n"


def test_only_the_two_cocofied_files_are_added(lvis_dir):
    write_splits(lvis_dir)

    run_program()

    assert sorted(p.name for p in lvis_dir.iterdir()) == [
        "lvis_v0.5_train.json",
        "lvis_v0.5_train_cocofied.json",
        "lvis_v0.5_val.json",
        "lvis_v0.5_val_cocofied.json",
    ]


def test_missing_train_file_fails_after_the_start_message(lvis_dir, capsys):
    write_json(lvis_dir / "lvis_v0.5_val.json", empty_lvis())

    with pytest.raises(FileNotFoundError):
        run_program()

    assert capsys.readouterr().out == "Start COCOfing lvis_v0.5_train.\n"
    assert not (lvis_dir / "lvis_v0.5_train_cocofied.json").exists()
    assert not (lvis_dir / "lvis_v0.5_val_cocofied.json").exists()


def test_missing_val_file_fails_after_train_was_written(lvis_dir, capsys):
    train = {
        "images": [image(1)],
        "categories": [{"id": 2, "synset": "kite.n.03", "name": "kite"}],
        "annotations": [{"id": 5, "image_id": 1, "category_id": 2}],
    }
    write_json(lvis_dir / "lvis_v0.5_train.json", train)

    with pytest.raises(FileNotFoundError):
        run_program()

    out = read_json(lvis_dir / "lvis_v0.5_train_cocofied.json")
    assert out["annotations"] == [{"id": 1, "image_id": 1, "category_id": 38}]
    assert out["categories"] == [{"id": 38, "synset": "kite.n.03", "name": "kite"}]
    assert not (lvis_dir / "lvis_v0.5_val_cocofied.json").exists()
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == "Start COCOfing lvis_v0.5_train."
    assert printed[-1] == "Start COCOfing lvis_v0.5_val."
    assert len(printed) == 3


def test_annotation_of_an_unknown_category_is_an_error(lvis_dir):
    train = {
        "images": [image(1)],
        "categories": [{"id": 2, "synset": "kite.n.03", "name": "kite"}],
        "annotations": [{"id": 5, "image_id": 1, "category_id": 3}],
    }
    write_splits(lvis_dir, train=train)

    with pytest.raises(KeyError):
        run_program()

    assert not (lvis_dir / "lvis_v0.5_train_cocofied.json").exists()


def test_second_run_writes_the_same_and_a_changed_input_replaces_the_output(lvis_dir):
    categories = [
        {"id": 1, "synset": "pizza.n.01", "name": "pizza"},
        {"id": 2, "synset": "sofa.n.01", "name": "sofa"},
    ]
    train = {
        "images": [image(1, neg=[2])],
        "categories": categories,
        "annotations": [{"id": 44, "image_id": 1, "category_id": 1}],
    }
    write_splits(lvis_dir, train=train)
    target = lvis_dir / "lvis_v0.5_train_cocofied.json"

    run_program()
    first = read_json(target)
    assert first["annotations"] == [{"id": 1, "image_id": 1, "category_id": 59}]
    assert [c["id"] for c in first["categories"]] == [59, 63]

    # the same run again: the cocofied file is no input, and it is written as before
    run_program()
    assert read_json(target) == first
    assert read_json(lvis_dir / "lvis_v0.5_train.json") == train

    # the input shrinks: the output is replaced, nothing of the former one is left
    train["annotations"] = []
    train["images"] = [image(1)]
    write_json(lvis_dir / "lvis_v0.5_train.json", train)
    run_program()
    assert read_json(target) == {
        "images": [
            {
                "id": 1,
                "file_name": "000000000001.jpg",
                "not_exhaustive_category_ids": [],
                "neg_category_ids": [],
            }
        ],
        "categories": [],
        "annotations": [],
    }


def test_without_the_variable_the_datasets_directory_of_the_working_directory_is_used(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("DETECTRON2_DATASETS", raising=False)
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "datasets" / "lvis"
    directory.mkdir(parents=True)
    val = {
        "images": [image(3)],
        "categories": [{"id": 8, "synset": "clock.n.01", "name": "clock"}],
        "annotations": [{"id": 1, "image_id": 3, "category_id": 8}],
    }
    write_splits(directory, val=val)

    run_program()

    out = read_json(directory / "lvis_v0.5_val_cocofied.json")
    assert out["annotations"] == [{"id": 1, "image_id": 3, "category_id": 85}]
    assert out["categories"] == [{"id": 85, "synset": "clock.n.01", "name": "clock"}]
    train_in = os.path.join("datasets", "lvis", "lvis_v0.5_train.json")
    train_out = os.path.join("datasets", "lvis", "lvis_v0.5_train_cocofied.json")
    val_in = os.path.join("datasets", "lvis", "lvis_v0.5_val.json")
    val_out = os.path.join("datasets", "lvis", "lvis_v0.5_val_cocofied.json")
    assert capsys.readouterr().out.splitlines() == [
        "Start COCOfing lvis_v0.5_train.",
        "{} is COCOfied and stored in {}.".format(train_in, train_out),
        "Start COCOfing lvis_v0.5_val.",
        "{} is COCOfied and stored in {}.".format(val_in, val_out),
    ]
