"""The annotation tool projects/PointSup/tools/prepare_coco_point_annotations_without_masks.py."""
import json
import os
import runpy
import sys

import numpy as np
import pytest


def find_tool():
    here = os.path.dirname(os.path.abspath(__file__))
    rel = os.path.join(
        "projects", "PointSup", "tools", "prepare_coco_point_annotations_without_masks.py"
    )
    for start in (here, os.getcwd()):
        cur = start
        while True:
            cand = os.path.join(cur, rel)
            if os.path.isfile(cand):
                return cand
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    raise RuntimeError(rel + " not found")


def run_tool(args):
    old = sys.argv
    sys.argv = ["prepare_coco_point_annotations_without_masks.py"] + list(args)
    try:
        runpy.run_path(find_tool(), run_name="__main__")
    finally:
        sys.argv = old


def coco_input():
    # image 1: 8 wide, 6 high. image 2: 4 wide, 4 high.
    return {
        "info": {"description": "tiny"},
        "images": [
            {"id": 1, "height": 6, "width": 8, "file_name": "a.jpg"},
            {"id": 2, "height": 4, "width": 4, "file_name": "b.jpg"},
        ],
        "categories": [{"id": 7, "name": "thing"}],
        "annotations": [
            {
                # polygon covering columns 0..3 of every row
                "id": 10,
                "image_id": 1,
                "category_id": 7,
                "iscrowd": 0,
                "area": 24.0,
                "bbox": [0, 0, 8, 6],
                "segmentation": [[0, 0, 4, 0, 4, 6, 0, 6]],
            },
            {
                # uncompressed RLE (column-major): the first 8 pixels, i.e. columns 0 and 1
                "id": 11,
                "image_id": 2,
                "category_id": 7,
                "iscrowd": 1,
                "area": 8.0,
                "bbox": [0, 0, 4, 4],
                "segmentation": {"size": [4, 4], "counts": [0, 8, 8]},
            },
            {
                # two polygons merged into one mask: columns 0..1 and columns 6..7
                "id": 12,
                "image_id": 1,
                "category_id": 7,
                "iscrowd": 0,
                "area": 24.0,
                "bbox": [0, 0, 8, 6],
                "segmentation": [[0, 0, 2, 0, 2, 6, 0, 6], [6, 0, 8, 0, 8, 6, 6, 6]],
            },
        ],
    }


def prepare(tmp_path, monkeypatch, data=None):
    ann_dir = tmp_path / "coco" / "annotations"
    ann_dir.mkdir(parents=True)
    source = ann_dir / "instances_train2017.json"
    source.write_text(json.dumps(coco_input() if data is None else data), encoding="utf-8")
    monkeypatch.setenv("DETECTRON2_DATASETS", str(tmp_path))
    return ann_dir, source


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def expected_points(rng, n, bbox):
    pts = rng.rand(n, 2)
    pts[:, 0] = pts[:, 0] * bbox[2] + bbox[0]
    pts[:, 1] = pts[:, 1] * bbox[3] + bbox[1]
    return np.floor(pts).astype(int).tolist()


def test_writes_point_annotations_without_masks_and_reports(tmp_path, monkeypatch, capsys):
    ann_dir, source = prepare(tmp_path, monkeypatch)
    before = source.read_text(encoding="utf-8")
    run_tool(["5"])
    target = ann_dir / "instances_train2017_n5_v1_without_masks.json"
    assert sorted(p.name for p in ann_dir.iterdir()) == [
        "instances_train2017.json",
        "instances_train2017_n5_v1_without_masks.json",
    ]
    assert capsys.readouterr().out == (
        "Start sampling 5 points per instance for annotations instances_train2017.\n"
        "{} is modified and stored in {}.\n".format(
            os.path.join(str(tmp_path), "coco/annotations", "instances_train2017.json"),
            os.path.join(
                str(tmp_path), "coco/annotations", "instances_train2017_n5_v1_without_masks.json"
            ),
        )
    )
    # the source file is left as it was
    assert source.read_text(encoding="utf-8") == before

    out = load(target)
    src = coco_input()
    assert sorted(out) == ["annotations", "categories", "images", "info"]
    assert out["images"] == src["images"]
    assert out["categories"] == src["categories"]
    assert out["info"] == src["info"]
    assert len(out["annotations"]) == 3
    for got, orig in zip(out["annotations"], src["annotations"]):
        assert sorted(got) == [
            "area", "bbox", "category_id", "id", "image_id", "iscrowd",
            "point_coords", "point_labels",
        ]
        for key in ("area", "bbox", "category_id", "id", "image_id", "iscrowd"):
            assert got[key] == orig[key]
        assert len(got["point_coords"]) == 5
        assert len(got["point_labels"]) == 5

    # the sampling is seeded with 12345: values observed on the original
    assert out["annotations"][0]["point_coords"] == [[7, 1], [1, 1], [4, 3], [7, 3], [5, 3]]
    assert out["annotations"][0]["point_labels"] == [0, 1, 0, 0, 0]
    assert out["annotations"][1]["point_coords"] == [[2, 3], [0, 0], [1, 2], [3, 3], [3, 2]]
    assert out["annotations"][1]["point_labels"] == [0, 1, 1, 0, 0]
    assert out["annotations"][2]["point_coords"] == [[5, 4], [3, 1], [3, 4], [7, 4], [6, 1]]
    assert out["annotations"][2]["point_labels"] == [0, 0, 0, 1, 1]


def test_points_follow_numpy_stream_seeded_12345_and_labels_read_the_mask(tmp_path, monkeypatch):
    data = coco_input()
    data["annotations"][0]["bbox"] = [1, 2, 6, 3]
    data["annotations"][2]["bbox"] = [2.5, 0.5, 5.5, 5.5]
    ann_dir, _ = prepare(tmp_path, monkeypatch, data)
    run_tool(["40"])
    out = load(ann_dir / "instances_train2017_n40_v1_without_masks.json")

    rng = np.random.RandomState(12345)
    inside = [
        lambda x, y: x < 4,
        lambda x, y: x < 2,
        lambda x, y: x < 2 or x >= 6,
    ]
    seen = set()
    for ann, is_inside in zip(out["annotations"], inside):
        coords = expected_points(rng, 40, ann["bbox"])
        assert ann["point_coords"] == coords
        assert ann["point_labels"] == [int(is_inside(x, y)) for x, y in coords]
        x0, y0, w, h = ann["bbox"]
        for x, y in coords:
            assert x0 - 1 < x < x0 + w and y0 - 1 < y < y0 + h
        seen.update(ann["point_labels"])
    assert seen == {0, 1}


def test_second_argument_repeats_with_a_continuing_random_stream(tmp_path, monkeypatch, capsys):
    ann_dir, _ = prepare(tmp_path, monkeypatch)
    run_tool(["3", "2"])
    names = sorted(p.name for p in ann_dir.iterdir())
    assert names == [
        "instances_train2017.json",
        "instances_train2017_n3_v1_without_masks.json",
        "instances_train2017_n3_v2_without_masks.json",
    ]
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4
    assert lines[0] == "Start sampling 3 points per instance for annotations instances_train2017."
    assert lines[2] == lines[0]
    assert lines[1].endswith("instances_train2017_n3_v1_without_masks.json.")
    assert lines[3].endswith("instances_train2017_n3_v2_without_masks.json.")

    rng = np.random.RandomState(12345)
    bboxes = [a["bbox"] for a in coco_input()["annotations"]]
    first = load(ann_dir / "instances_train2017_n3_v1_without_masks.json")
    second = load(ann_dir / "instances_train2017_n3_v2_without_masks.json")
    for out in (first, second):
        for ann, bbox in zip(out["annotations"], bboxes):
            assert ann["point_coords"] == expected_points(rng, 3, bbox)
    assert [a["point_coords"] for a in first["annotations"]] != [
        a["point_coords"] for a in second["annotations"]
    ]


def test_each_run_reseeds_so_a_repeated_run_writes_the_same_file(tmp_path, monkeypatch):
    ann_dir, _ = prepare(tmp_path, monkeypatch)
    target = ann_dir / "instances_train2017_n4_v1_without_masks.json"
    run_tool(["4"])
    first = load(target)
    np.random.seed(99)
    run_tool(["4"])
    assert load(target) == first
    assert first["annotations"][0]["point_coords"] == [[7, 1], [1, 1], [4, 3], [7, 3]]


def test_zero_points_and_no_annotations(tmp_path, monkeypatch):
    ann_dir, _ = prepare(tmp_path, monkeypatch)
    run_tool(["0"])
    out = load(ann_dir / "instances_train2017_n0_v1_without_masks.json")
    assert [a["point_coords"] for a in out["annotations"]] == [[], [], []]
    assert [a["point_labels"] for a in out["annotations"]] == [[], [], []]
    assert all("segmentation" not in a for a in out["annotations"])

    data = coco_input()
    data["annotations"] = []
    (ann_dir / "instances_train2017.json").write_text(json.dumps(data), encoding="utf-8")
    run_tool(["2"])
    out = load(ann_dir / "instances_train2017_n2_v1_without_masks.json")
    assert out["annotations"] == []
    assert out["images"] == data["images"]


def test_compressed_rle_segmentation_is_decoded(tmp_path, monkeypatch):
    data = coco_input()
    # compressed form of the 4x4 mask whose columns 0 and 1 are set
    data["annotations"] = [
        {
            "id": 5,
            "image_id": 2,
            "category_id": 7,
            "iscrowd": 1,
            "bbox": [0, 0, 4, 4],
            "segmentation": {"size": [4, 4], "counts": "088"},
        }
    ]
    ann_dir, _ = prepare(tmp_path, monkeypatch, data)
    run_tool(["30"])
    out = load(ann_dir / "instances_train2017_n30_v1_without_masks.json")
    ann = out["annotations"][0]
    assert ann["point_coords"] == expected_points(np.random.RandomState(12345), 30, [0, 0, 4, 4])
    assert ann["point_labels"] == [int(x < 2) for x, _ in ann["point_coords"]]
    assert set(ann["point_labels"]) == {0, 1}


def test_rejected_command_lines(tmp_path, monkeypatch):
    ann_dir, _ = prepare(tmp_path, monkeypatch)
    with pytest.raises(AssertionError) as info:
        run_tool([])
    assert str(info.value) == "Please provide number of points to sample per instance"
    with pytest.raises(ValueError):
        run_tool(["ten"])
    assert [p.name for p in ann_dir.iterdir()] == ["instances_train2017.json"]


def test_missing_source_file_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("DETECTRON2_DATASETS", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        run_tool(["2"])
    assert list(tmp_path.iterdir()) == []
