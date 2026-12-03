"""Behavior of the program tools/visualize_data.py, run the way a user runs it."""

import contextlib
import io
import numpy as np
import os
import runpy
import sys
import cv2
import pytest

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCRIPT = os.path.join(ROOT, "tools", "visualize_data.py")

# A background that is far from every color the visualizer picks for an instance.
BG_BGR = (160, 110, 60)
HEIGHT, WIDTH = 120, 160


class StopProgram(Exception):
    pass


class StopAfterSaves(io.StringIO):
    """Standard output that ends the program when it announces one more image than `limit`."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def write(self, text):
        if "Saving to" in text and self.getvalue().count("Saving to") >= self.limit:
            raise StopProgram()
        return super().write(text)


def run_program(argv, stdout=None):
    out = io.StringIO() if stdout is None else stdout
    err = io.StringIO()
    saved_argv = sys.argv
    sys.argv = [SCRIPT] + [str(a) for a in argv]
    code = None
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                runpy.run_path(SCRIPT, run_name="__main__")
            except SystemExit as exc:
                code = exc.code
    finally:
        sys.argv = saved_argv
    return code, out.getvalue(), err.getvalue()


def saving_lines(stdout_text):
    return [line for line in stdout_text.splitlines() if line.startswith("Saving to")]


def expected_line(out_dir, name):
    return "Saving to {} ...".format(os.path.join(str(out_dir), name))


def write_image(path, height=HEIGHT, width=WIDTH):
    img = np.empty((height, width, 3), np.uint8)
    img[:] = BG_BGR
    assert cv2.imwrite(str(path), img)
    return img


def read_image(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert img is not None, path
    return img


def changed(img, reference, threshold=10):
    return np.abs(img.astype(int) - reference.astype(int)).max(axis=2) > threshold


def record(path, image_id, boxes=(), height=HEIGHT, width=WIDTH):
    return {
        "file_name": str(path),
        "image_id": image_id,
        "height": height,
        "width": width,
        "annotations": [
            {"bbox": list(box), "bbox_mode": BoxMode.XYXY_ABS, "category_id": 0} for box in boxes
        ],
    }


@pytest.fixture
def register():
    names = []

    def do_register(name, dicts, **metadata):
        DatasetCatalog.register(name, lambda: dicts)
        names.append(name)
        MetadataCatalog.get(name).set(thing_classes=["cat"], **metadata)
        return name

    state = np.random.get_state()
    np.random.seed(0)
    yield do_register
    np.random.set_state(state)
    for name in names:
        DatasetCatalog.remove(name)
        MetadataCatalog.remove(name)


def train_opt(*names):
    return ["DATASETS.TRAIN", repr(tuple(names))]


def test_help_names_the_options(tmp_path):
    out_dir = tmp_path / "out"
    code, out, _ = run_program(["--output-dir", out_dir, "--help"])
    assert code == 0
    for option in ("--source", "--config-file", "--output-dir", "--show"):
        assert option in out
    assert "annotation" in out and "dataloader" in out
    assert not out_dir.exists()


def test_source_is_required(tmp_path, register):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vd_required", [record(path, 1)])
    out_dir = tmp_path / "out"
    code, out, err = run_program(["--output-dir", out_dir] + train_opt(name))
    assert code == 2
    assert "--source" in err
    assert saving_lines(out) == []
    assert not out_dir.exists()


def test_source_outside_its_choices_is_refused(tmp_path, register):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vd_choice", [record(path, 1)])
    out_dir = tmp_path / "out"
    code, out, err = run_program(
        ["--source", "annotations", "--output-dir", out_dir] + train_opt(name)
    )
    assert code == 2
    assert "--source" in err
    assert saving_lines(out) == []
    assert not out_dir.exists()


def test_annotation_source_saves_every_image_under_its_basename(tmp_path, register):
    (tmp_path / "images" / "sub").mkdir(parents=True)
    first = tmp_path / "images" / "boxed.png"
    second = tmp_path / "images" / "sub" / "plain.png"
    original = write_image(first)
    write_image(second)
    name = register(
        "nanolize_vd_annotation",
        [record(first, 1, boxes=[(40, 50, 100, 100)]), record(second, 2)],
    )
    out_dir = tmp_path / "out" / "nested"

    code, out, _ = run_program(
        ["--source", "annotation", "--output-dir", out_dir] + train_opt(name)
    )

    assert code is None
    assert saving_lines(out) == [
        expected_line(out_dir, "boxed.png"),
        expected_line(out_dir, "plain.png"),
    ]
    assert sorted(os.listdir(out_dir)) == ["boxed.png", "plain.png"]

    # an image without annotations is saved as it was read, at its own size
    plain = read_image(out_dir / "plain.png")
    assert plain.shape == (HEIGHT, WIDTH, 3)
    assert not changed(plain, original, threshold=3).any()

    # the annotated one carries a drawing where its box is, and nowhere else
    boxed = read_image(out_dir / "boxed.png")
    assert boxed.shape == (HEIGHT, WIDTH, 3)
    mask = changed(boxed, original)
    rows, cols = np.nonzero(mask)
    assert len(rows) > 100
    assert abs(int(rows.min()) - 50) <= 6 and abs(int(rows.max()) - 100) <= 6
    assert abs(int(cols.min()) - 40) <= 6 and abs(int(cols.max()) - 100) <= 6
    assert not changed(boxed, original, threshold=3)[:, 110:].any()
    assert not changed(boxed, original, threshold=3)[:40, :].any()

    # the input images are left alone
    assert sorted(os.listdir(tmp_path / "images")) == ["boxed.png", "sub"]
    assert np.array_equal(read_image(first), original)


def test_second_run_into_the_same_directory_overwrites(tmp_path, register):
    path = tmp_path / "a.png"
    original = write_image(path)
    dicts = [record(path, 1)]
    name = register("nanolize_vd_rerun", dicts)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("kept", encoding="utf-8")
    argv = ["--source", "annotation", "--output-dir", out_dir] + train_opt(name)

    code, out, _ = run_program(argv)
    assert code is None
    assert saving_lines(out) == [expected_line(out_dir, "a.png")]
    assert not changed(read_image(out_dir / "a.png"), original, threshold=3).any()

    # the dataset now has an annotation: the same file name is written again
    dicts[0] = record(path, 1, boxes=[(40, 50, 100, 100)])
    code, out, _ = run_program(argv)
    assert code is None
    assert saving_lines(out) == [expected_line(out_dir, "a.png")]
    assert sorted(os.listdir(out_dir)) == ["a.png", "keep.txt"]
    assert changed(read_image(out_dir / "a.png"), original)[45:105, 35:105].sum() > 100
    assert (out_dir / "keep.txt").read_text(encoding="utf-8") == "kept"


def test_config_file_names_the_dataset_and_options_override_it(tmp_path, register):
    path_a = tmp_path / "a.png"
    path_b = tmp_path / "b.png"
    write_image(path_a)
    write_image(path_b)
    name_a = register("nanolize_vd_cfg_a", [record(path_a, 1)])
    name_b = register("nanolize_vd_cfg_b", [record(path_b, 2)])
    config = tmp_path / "config.yaml"
    config.write_text('DATASETS:\n  TRAIN: ("{}",)\n'.format(name_a), encoding="utf-8")

    out_file = tmp_path / "from_file"
    code, out, _ = run_program(
        ["--source", "annotation", "--config-file", config, "--output-dir", out_file]
    )
    assert code is None
    assert saving_lines(out) == [expected_line(out_file, "a.png")]
    assert os.listdir(out_file) == ["a.png"]

    out_opts = tmp_path / "from_opts"
    code, out, _ = run_program(
        ["--source", "annotation", "--config-file", config, "--output-dir", out_opts]
        + train_opt(name_b)
    )
    assert code is None
    assert saving_lines(out) == [expected_line(out_opts, "b.png")]
    assert os.listdir(out_opts) == ["b.png"]


def test_all_training_datasets_are_visualized_in_order(tmp_path, register):
    paths = [tmp_path / "one.png", tmp_path / "two.png", tmp_path / "three.png"]
    for path in paths:
        write_image(path)
    name_a = register("nanolize_vd_multi_a", [record(paths[0], 1), record(paths[1], 2)])
    name_b = register("nanolize_vd_multi_b", [record(paths[2], 3)])
    out_dir = tmp_path / "out"

    code, out, _ = run_program(
        ["--source", "annotation", "--output-dir", out_dir] + train_opt(name_b, name_a)
    )

    assert code is None
    assert saving_lines(out) == [
        expected_line(out_dir, "three.png"),
        expected_line(out_dir, "one.png"),
        expected_line(out_dir, "two.png"),
    ]
    assert sorted(os.listdir(out_dir)) == ["one.png", "three.png", "two.png"]


@pytest.mark.parametrize("flags", [[], ["--show"]])
def test_empty_dataset_creates_the_directory_and_saves_nothing(tmp_path, register, flags):
    name = register("nanolize_vd_empty", [])
    out_dir = tmp_path / "out"
    code, out, _ = run_program(
        ["--source", "annotation", "--output-dir", out_dir] + flags + train_opt(name)
    )
    assert code is None
    assert saving_lines(out) == []
    assert out_dir.is_dir()
    assert os.listdir(out_dir) == []


def test_keypoint_models_skip_images_without_visible_keypoints(tmp_path, register):
    visible = tmp_path / "visible.png"
    hidden = tmp_path / "hidden.png"
    none = tmp_path / "none.png"
    for path in (visible, hidden, none):
        write_image(path)

    def with_keypoints(path, image_id, visibility):
        dic = record(path, image_id, boxes=[(40, 50, 100, 100)])
        dic["annotations"][0]["keypoints"] = [60, 70, visibility, 80, 90, visibility]
        return dic

    dicts = [
        with_keypoints(hidden, 1, 0),
        record(none, 2, boxes=[(40, 50, 100, 100)]),
        with_keypoints(visible, 3, 2),
    ]
    name = register("nanolize_vd_keypoints", dicts)

    out_on = tmp_path / "on"
    code, out, _ = run_program(
        ["--source", "annotation", "--output-dir", out_on]
        + train_opt(name)
        + ["MODEL.KEYPOINT_ON", "True"]
    )
    assert code is None
    assert saving_lines(out) == [expected_line(out_on, "visible.png")]
    assert os.listdir(out_on) == ["visible.png"]

    out_off = tmp_path / "off"
    code, out, _ = run_program(
        ["--source", "annotation", "--output-dir", out_off] + train_opt(name)
    )
    assert code is None
    assert saving_lines(out) == [
        expected_line(out_off, "hidden.png"),
        expected_line(out_off, "none.png"),
        expected_line(out_off, "visible.png"),
    ]
    assert sorted(os.listdir(out_off)) == ["hidden.png", "none.png", "visible.png"]


def test_dataloader_source_saves_preprocessed_images_named_by_image_id(tmp_path, register):
    path = tmp_path / "small.png"
    write_image(path, height=20, width=30)
    name = register(
        "nanolize_vd_loader",
        [record(path, 37, boxes=[(5, 5, 20, 15)], height=20, width=30)],
    )
    opts = train_opt(name) + ["INPUT.MIN_SIZE_TRAIN", "(40,)", "SOLVER.IMS_PER_BATCH", "1"]

    # the training loader does not end by itself: stop the program at its second announcement
    out_dir = tmp_path / "loader"
    stdout = StopAfterSaves(1)
    with pytest.raises(StopProgram):
        run_program(["--source", "dataloader", "--output-dir", out_dir] + opts, stdout=stdout)
    assert saving_lines(stdout.getvalue()) == [expected_line(out_dir, "37.jpg")]
    assert os.listdir(out_dir) == ["37.jpg"]
    # shortest edge resized from 20 to 40 by the loader's augmentation
    assert read_image(out_dir / "37.jpg").shape == (40, 60, 3)

    # the annotation source shows the same record as it is on disk
    out_plain = tmp_path / "plain"
    code, out, _ = run_program(["--source", "annotation", "--output-dir", out_plain] + opts)
    assert code is None
    assert saving_lines(out) == [expected_line(out_plain, "small.png")]
    assert read_image(out_plain / "small.png").shape == (20, 30, 3)
