"""Behavior of the program tools/visualize_json_results.py, run the way a user runs it."""

import contextlib
import io
import json
import numpy as np
import os
import runpy
import sys
import cv2
import pycocotools.mask as mask_util
import pytest

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCRIPT = os.path.join(ROOT, "tools", "visualize_json_results.py")

# A background that is far from every color the visualizer picks for an instance.
BG_BGR = (160, 110, 60)
HEIGHT, WIDTH = 120, 160
LONG_NAME = "w" * 30
# a prediction box given as the results file gives it (x, y, width, height), in the upper left
PRED_BOX = [20, 40, 40, 40]
# a ground truth box (x0, y0, x1, y1) in the lower right
GT_BOX = (100, 60, 150, 110)


def run_program(argv):
    out, err = io.StringIO(), io.StringIO()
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


def write_image(path):
    img = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    img[:] = BG_BGR
    assert cv2.imwrite(str(path), img)
    return img


def read_halves(path):
    """The two halves of a written image as (changed pixels left, changed pixels right)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert img is not None, path
    assert img.shape == (HEIGHT, 2 * WIDTH, 3)
    background = np.array(BG_BGR, dtype=int)
    diff = np.abs(img.astype(int) - background).max(axis=2)
    return diff[:, :WIDTH], diff[:, WIDTH:]


def pred_region(diff):
    # the prediction box with a margin for its outline
    return diff[35:85, 15:65] > 10


def record(path, image_id, boxes=()):
    return {
        "file_name": str(path),
        "image_id": image_id,
        "height": HEIGHT,
        "width": WIDTH,
        "annotations": [
            {"bbox": list(box), "bbox_mode": BoxMode.XYXY_ABS, "category_id": 0} for box in boxes
        ],
    }


def prediction(image_id, score, category_id=7, bbox=None, **extra):
    pred = {
        "image_id": image_id,
        "category_id": category_id,
        "bbox": PRED_BOX if bbox is None else bbox,
        "score": score,
    }
    pred.update(extra)
    return pred


@pytest.fixture
def register():
    names = []

    def do_register(name, dicts, **metadata):
        DatasetCatalog.register(name, lambda: dicts)
        names.append(name)
        MetadataCatalog.get(name).set(thing_classes=["cat", LONG_NAME], **metadata)
        return name

    state = np.random.get_state()
    np.random.seed(0)
    yield do_register
    np.random.set_state(state)
    for name in names:
        DatasetCatalog.remove(name)
        MetadataCatalog.remove(name)


@pytest.fixture
def results(tmp_path):
    def write(predictions):
        path = tmp_path / "results.json"
        path.write_text(json.dumps(predictions), encoding="utf-8")
        return path

    return write


COCO_LIKE = {"thing_dataset_id_to_contiguous_id": {7: 0, 9: 1}}


def test_help_names_the_options(tmp_path):
    out_dir = tmp_path / "out"
    code, out, _ = run_program(["--output", out_dir, "--help"])
    assert code == 0
    for option in ("--input", "--output", "--dataset", "--conf-threshold"):
        assert option in out
    assert not out_dir.exists()


@pytest.mark.parametrize("missing", ["--input", "--output"])
def test_input_and_output_are_required(tmp_path, register, results, missing):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vj_required", [record(path, 1)], **COCO_LIKE)
    out_dir = tmp_path / "out"
    given = {"--input": results([]), "--output": out_dir}
    del given[missing]
    argv = ["--dataset", name]
    for option, value in given.items():
        argv += [option, value]

    code, _, err = run_program(argv)

    assert code == 2
    assert missing in err
    assert not out_dir.exists()


def test_conf_threshold_must_be_a_number(tmp_path, register, results):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vj_number", [record(path, 1)], **COCO_LIKE)
    out_dir = tmp_path / "out"
    code, _, err = run_program(
        ["--input", results([]), "--output", out_dir, "--dataset", name]
        + ["--conf-threshold", "high"]
    )
    assert code == 2
    assert "--conf-threshold" in err
    assert not out_dir.exists()


def test_predictions_left_and_ground_truth_right(tmp_path, register, results):
    (tmp_path / "images").mkdir()
    both = tmp_path / "images" / "both.png"
    gt_only = tmp_path / "images" / "gt_only.png"
    neither = tmp_path / "images" / "neither.png"
    for path in (both, gt_only, neither):
        write_image(path)
    name = register(
        "nanolize_vj_sides",
        [record(both, 1, boxes=[GT_BOX]), record(gt_only, 2, boxes=[GT_BOX]), record(neither, 3)],
        **COCO_LIKE,
    )
    out_dir = tmp_path / "out" / "nested"
    # image 99 is not in the dataset: its prediction is of no image
    preds = [prediction(1, 0.9), prediction(99, 0.9)]

    code, out, _ = run_program(["--input", results(preds), "--output", out_dir, "--dataset", name])

    assert code is None
    assert "Saving" not in out
    assert sorted(os.listdir(out_dir)) == ["both.png", "gt_only.png", "neither.png"]

    left, right = read_halves(out_dir / "both.png")
    rows, cols = np.nonzero(left > 10)
    # the box given as x, y, width, height = 20, 40, 40, 40 spans 20..60 and 40..80
    assert abs(int(rows.min()) - 40) <= 6 and abs(int(rows.max()) - 80) <= 6
    assert abs(int(cols.min()) - 20) <= 6
    assert 60 <= int(cols.max()) < 95
    rows, cols = np.nonzero(right > 10)
    assert abs(int(rows.min()) - 60) <= 6 and abs(int(rows.max()) - 110) <= 6
    assert abs(int(cols.min()) - 100) <= 6 and abs(int(cols.max()) - 150) <= 6

    left, right = read_halves(out_dir / "gt_only.png")
    assert int(left.max()) <= 3
    assert (right[55:115, 95:155] > 10).sum() > 100
    assert int(right[:50].max()) <= 3

    left, right = read_halves(out_dir / "neither.png")
    assert int(left.max()) <= 3 and int(right.max()) <= 3


@pytest.mark.parametrize(
    "flags, score, drawn",
    [
        ([], 0.9, True),
        ([], 0.51, True),
        ([], 0.5, False),
        ([], 0.1, False),
        (["--conf-threshold", "0.4"], 0.5, True),
        (["--conf-threshold", "0.4"], 0.4, False),
        (["--conf-threshold", "0.95"], 0.9, False),
        (["--conf-threshold", "0"], 0.1, True),
        (["--conf-threshold", "-1"], 0.0, True),
    ],
)
def test_only_scores_above_the_threshold_are_drawn(
    tmp_path, register, results, flags, score, drawn
):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vj_threshold", [record(path, 1)], **COCO_LIKE)
    out_dir = tmp_path / "out"

    code, _, _ = run_program(
        ["--input", results([prediction(1, score)]), "--output", out_dir, "--dataset", name] + flags
    )

    assert code is None
    left, right = read_halves(out_dir / "a.png")
    if drawn:
        assert pred_region(left).sum() > 100
    else:
        assert int(left.max()) <= 3
    assert int(right.max()) <= 3


def test_threshold_selects_among_the_predictions_of_one_image(tmp_path, register, results):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vj_select", [record(path, 1)], **COCO_LIKE)
    out_dir = tmp_path / "out"
    preds = [
        prediction(1, 0.3, bbox=[100, 60, 50, 50]),
        prediction(1, 0.8),
        prediction(1, 0.5, bbox=[100, 10, 40, 30]),
    ]

    code, _, _ = run_program(["--input", results(preds), "--output", out_dir, "--dataset", name])

    assert code is None
    left, _ = read_halves(out_dir / "a.png")
    assert pred_region(left).sum() > 100
    assert int(left[:, 95:].max()) <= 3


def test_category_ids_are_mapped_by_the_dataset_metadata(tmp_path, register, results):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vj_mapping", [record(path, 1)], **COCO_LIKE)
    argv = ["--dataset", name]

    # id 7 is class 0, "cat": its label ends near the box
    short_dir = tmp_path / "short"
    code, _, _ = run_program(
        ["--input", results([prediction(1, 0.9, category_id=7)]), "--output", short_dir] + argv
    )
    assert code is None
    left, _ = read_halves(short_dir / "a.png")
    assert pred_region(left).sum() > 100
    assert int(left[:, 100:].max()) <= 3

    # id 9 is class 1, the long name: its label runs far to the right of the box
    long_dir = tmp_path / "long"
    code, _, _ = run_program(
        ["--input", results([prediction(1, 0.9, category_id=9)]), "--output", long_dir] + argv
    )
    assert code is None
    left, _ = read_halves(long_dir / "a.png")
    assert (left[30:60, 100:] > 10).sum() > 50
    assert int(left[90:].max()) <= 3


def test_lvis_dataset_without_a_mapping_counts_categories_from_one(tmp_path, register, results):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vj_lvis_like", [record(path, 1)])
    argv = ["--dataset", name]

    short_dir = tmp_path / "short"
    code, _, _ = run_program(
        ["--input", results([prediction(1, 0.9, category_id=1)]), "--output", short_dir] + argv
    )
    assert code is None
    left, _ = read_halves(short_dir / "a.png")
    assert pred_region(left).sum() > 100
    assert int(left[:, 100:].max()) <= 3

    long_dir = tmp_path / "long"
    code, _, _ = run_program(
        ["--input", results([prediction(1, 0.9, category_id=2)]), "--output", long_dir] + argv
    )
    assert code is None
    left, _ = read_halves(long_dir / "a.png")
    assert (left[30:60, 100:] > 10).sum() > 50


def test_dataset_without_a_mapping_and_not_lvis_is_unsupported(tmp_path, register, results):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vj_plain_set", [record(path, 1)])
    out_dir = tmp_path / "out"

    with pytest.raises(ValueError) as info:
        run_program(
            ["--input", results([prediction(1, 0.9)]), "--output", out_dir, "--dataset", name]
        )

    assert str(info.value) == "Unsupported dataset: nanolize_vj_plain_set"
    assert not out_dir.exists()


def test_rle_segmentation_of_a_prediction_is_filled(tmp_path, register, results):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vj_masks", [record(path, 1)], **COCO_LIKE)
    bitmask = np.zeros((HEIGHT, WIDTH), np.uint8)
    bitmask[40:80, 20:60] = 1
    rle = mask_util.encode(np.asfortranarray(bitmask))
    rle["counts"] = rle["counts"].decode("ascii")
    argv = ["--dataset", name]

    def interior(out_dir):
        left, right = read_halves(out_dir / "a.png")
        assert pred_region(left).sum() > 100
        assert int(right.max()) <= 3
        # inside the box, below its label and off its outline
        return left[64:76, 26:54]

    box_dir = tmp_path / "box"
    code, _, _ = run_program(["--input", results([prediction(1, 0.9)]), "--output", box_dir] + argv)
    assert code is None
    assert int(interior(box_dir).max()) <= 3

    mask_dir = tmp_path / "mask"
    preds = [prediction(1, 0.9, segmentation=rle)]
    code, _, _ = run_program(["--input", results(preds), "--output", mask_dir] + argv)
    assert code is None
    assert int(interior(mask_dir).min()) > 10


def test_second_run_overwrites_what_the_first_wrote(tmp_path, register, results):
    path = tmp_path / "a.png"
    write_image(path)
    name = register("nanolize_vj_rerun", [record(path, 1)], **COCO_LIKE)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("kept", encoding="utf-8")

    code, _, _ = run_program(["--input", results([]), "--output", out_dir, "--dataset", name])
    assert code is None
    left, right = read_halves(out_dir / "a.png")
    assert int(left.max()) <= 3 and int(right.max()) <= 3

    code, _, _ = run_program(
        ["--input", results([prediction(1, 0.9)]), "--output", out_dir, "--dataset", name]
    )
    assert code is None
    assert sorted(os.listdir(out_dir)) == ["a.png", "keep.txt"]
    left, right = read_halves(out_dir / "a.png")
    assert pred_region(left).sum() > 100
    assert int(right.max()) <= 3
    assert (out_dir / "keep.txt").read_text(encoding="utf-8") == "kept"


def test_empty_dataset_creates_the_directory_and_writes_nothing(tmp_path, register, results):
    name = register("nanolize_vj_empty", [], **COCO_LIKE)
    out_dir = tmp_path / "out"
    code, _, _ = run_program(
        ["--input", results([prediction(1, 0.9)]), "--output", out_dir, "--dataset", name]
    )
    assert code is None
    assert out_dir.is_dir()
    assert os.listdir(out_dir) == []
