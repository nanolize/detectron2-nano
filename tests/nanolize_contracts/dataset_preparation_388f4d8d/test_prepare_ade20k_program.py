"""Tests of the program datasets/prepare_ade20k_sem_seg.py, run as a user runs it."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROGRAM = Path(__file__).resolve().parents[3] / "datasets" / "prepare_ade20k_sem_seg.py"
SPLITS = ("training", "validation")


def run_program():
    saved = sys.argv
    sys.argv = [str(PROGRAM)]
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = saved


def make_layout(root):
    base = root / "ADEChallengeData2016"
    for split in SPLITS:
        (base / "annotations" / split).mkdir(parents=True)
    return base


def write_png(path, values, dtype=np.uint8):
    Image.fromarray(np.array(values, dtype=dtype)).save(str(path))


def read_png(path):
    with Image.open(str(path)) as img:
        return np.array(img)


def names(directory):
    return sorted(p.name for p in directory.iterdir())


@pytest.fixture
def ade(tmp_path, monkeypatch):
    monkeypatch.setenv("DETECTRON2_DATASETS", str(tmp_path))
    return make_layout(tmp_path)


def test_labels_are_shifted_down_by_one_and_zero_becomes_255(ade):
    train = [[0, 1, 2], [150, 255, 7]]
    val = [[3, 0], [0, 151], [254, 1]]
    write_png(ade / "annotations" / "training" / "ADE_train_00000001.png", train)
    write_png(ade / "annotations" / "validation" / "ADE_val_00000001.png", val)

    run_program()

    out_train = read_png(ade / "annotations_detectron2" / "training" / "ADE_train_00000001.png")
    out_val = read_png(ade / "annotations_detectron2" / "validation" / "ADE_val_00000001.png")
    assert out_train.dtype == np.uint8
    assert out_train.shape == (2, 3)
    assert out_train.tolist() == [[255, 0, 1], [149, 254, 6]]
    assert out_val.dtype == np.uint8
    assert out_val.shape == (3, 2)
    assert out_val.tolist() == [[2, 255], [255, 150], [253, 0]]
    # the source annotations stay as they were
    assert read_png(ade / "annotations" / "training" / "ADE_train_00000001.png").tolist() == train
    assert read_png(ade / "annotations" / "validation" / "ADE_val_00000001.png").tolist() == val


@pytest.mark.parametrize("value, expected", [(0, 255), (1, 0), (2, 1), (150, 149), (255, 254)])
def test_single_pixel_boundaries(ade, value, expected):
    write_png(ade / "annotations" / "training" / "one.png", [[value]])

    run_program()

    out = read_png(ade / "annotations_detectron2" / "training" / "one.png")
    assert out.shape == (1, 1)
    assert out.tolist() == [[expected]]
    assert names(ade / "annotations_detectron2" / "validation") == []


def test_every_file_of_both_splits_is_converted_under_its_own_name(ade):
    train_files = {"a.png": [[1, 2]], "b.png": [[0]], "c.png": [[10], [20], [30]]}
    val_files = {"x.png": [[5, 6, 7, 8]], "y.png": [[0, 0], [1, 1]]}
    for name, values in train_files.items():
        write_png(ade / "annotations" / "training" / name, values)
    for name, values in val_files.items():
        write_png(ade / "annotations" / "validation" / name, values)

    run_program()

    out = ade / "annotations_detectron2"
    assert names(out) == ["training", "validation"]
    assert names(out / "training") == ["a.png", "b.png", "c.png"]
    assert names(out / "validation") == ["x.png", "y.png"]
    assert read_png(out / "training" / "a.png").tolist() == [[0, 1]]
    assert read_png(out / "training" / "b.png").tolist() == [[255]]
    assert read_png(out / "training" / "c.png").tolist() == [[9], [19], [29]]
    assert read_png(out / "validation" / "x.png").tolist() == [[4, 5, 6, 7]]
    assert read_png(out / "validation" / "y.png").tolist() == [[255, 255], [0, 0]]
    # nothing is added to the source directories
    assert names(ade / "annotations" / "training") == ["a.png", "b.png", "c.png"]
    assert names(ade / "annotations" / "validation") == ["x.png", "y.png"]


def test_empty_annotation_directories_give_empty_output_directories(ade):
    run_program()

    out = ade / "annotations_detectron2"
    assert (out / "training").is_dir()
    assert (out / "validation").is_dir()
    assert names(out / "training") == []
    assert names(out / "validation") == []


def test_missing_validation_directory_fails_after_training_was_converted(ade):
    write_png(ade / "annotations" / "training" / "t.png", [[4, 0]])
    (ade / "annotations" / "validation").rmdir()

    with pytest.raises(FileNotFoundError):
        run_program()

    assert read_png(ade / "annotations_detectron2" / "training" / "t.png").tolist() == [[3, 255]]


def test_sixteen_bit_annotation_is_rejected(ade):
    write_png(ade / "annotations" / "training" / "wide.png", [[1, 300]], dtype=np.uint16)

    with pytest.raises(AssertionError):
        run_program()

    assert not (ade / "annotations_detectron2" / "training" / "wide.png").exists()


def test_second_run_overwrites_outputs_and_follows_changed_inputs(ade):
    src = ade / "annotations" / "training" / "again.png"
    out = ade / "annotations_detectron2" / "training" / "again.png"
    write_png(src, [[1, 2, 3]])

    run_program()
    assert read_png(out).tolist() == [[0, 1, 2]]

    # the same run repeated: existing output directories are accepted, the result is the same
    run_program()
    assert read_png(out).tolist() == [[0, 1, 2]]
    assert names(ade / "annotations_detectron2" / "training") == ["again.png"]

    # an input that changed, and a new one, show in the next run
    write_png(src, [[0, 9], [8, 0]])
    write_png(ade / "annotations" / "validation" / "new.png", [[100]])
    run_program()
    assert read_png(out).tolist() == [[255, 8], [7, 255]]
    assert read_png(ade / "annotations_detectron2" / "validation" / "new.png").tolist() == [[99]]


def test_output_is_not_converted_a_second_time(ade):
    # the output directory is no input: a second run does not shift the labels again
    write_png(ade / "annotations" / "validation" / "v.png", [[2, 1, 0]])

    run_program()
    run_program()

    assert read_png(ade / "annotations_detectron2" / "validation" / "v.png").tolist() == [[1, 0, 255]]
    assert read_png(ade / "annotations" / "validation" / "v.png").tolist() == [[2, 1, 0]]


def test_without_the_variable_the_datasets_directory_of_the_working_directory_is_used(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("DETECTRON2_DATASETS", raising=False)
    monkeypatch.chdir(tmp_path)
    base = make_layout(tmp_path / "datasets")
    write_png(base / "annotations" / "training" / "d.png", [[0, 13]])

    run_program()

    assert read_png(base / "annotations_detectron2" / "training" / "d.png").tolist() == [[255, 12]]
    assert names(tmp_path) == ["datasets"]


def test_the_variable_selects_the_dataset_root(tmp_path, monkeypatch):
    # a datasets directory in the working directory is left alone when the variable names another
    monkeypatch.chdir(tmp_path)
    local = make_layout(tmp_path / "datasets")
    write_png(local / "annotations" / "training" / "local.png", [[5]])
    other = make_layout(tmp_path / "elsewhere")
    write_png(other / "annotations" / "training" / "far.png", [[5]])
    monkeypatch.setenv("DETECTRON2_DATASETS", str(tmp_path / "elsewhere"))

    run_program()

    assert read_png(other / "annotations_detectron2" / "training" / "far.png").tolist() == [[4]]
    assert not (local / "annotations_detectron2").exists()
