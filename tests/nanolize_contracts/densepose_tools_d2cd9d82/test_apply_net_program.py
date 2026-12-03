import contextlib
import io
import os
import runpy
import sys

import pytest


def find_densepose_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.getcwd()]
    while True:
        candidates.append(here)
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    for base in candidates:
        path = os.path.join(base, "projects", "DensePose")
        if os.path.isfile(os.path.join(path, "apply_net.py")):
            return path
    raise RuntimeError("projects/DensePose not found")


# One stream for the whole file: the program's logger keeps the standard output
# it met first, as it does in the one process a user runs it in.
STDOUT = io.StringIO()


def run_program(args):
    """Run the program as ``python apply_net.py <args>`` and return (exit code, stdout, stderr)."""
    directory = find_densepose_dir()
    old_argv = sys.argv
    old_path = list(sys.path)
    err = io.StringIO()
    start = len(STDOUT.getvalue())
    code = None
    sys.argv = ["apply_net.py"] + [str(a) for a in args]
    sys.path.insert(0, directory)
    try:
        with contextlib.redirect_stdout(STDOUT), contextlib.redirect_stderr(err):
            try:
                runpy.run_path(os.path.join(directory, "apply_net.py"), run_name="__main__")
            except SystemExit as exc:
                code = exc.code
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
    return code, STDOUT.getvalue()[start:], err.getvalue()


@pytest.fixture(autouse=True)
def fixed_terminal_width(monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")


def config_path():
    return os.path.join(find_densepose_dir(), "configs", "densepose_rcnn_R_50_FPN_s1x.yaml")


# the options that keep a run small and on the processor
SMALL = ["--opts", "MODEL.DEVICE", "cpu", "INPUT.MIN_SIZE_TEST", "64",
         "MODEL.RPN.POST_NMS_TOPK_TEST", "10"]
# a score threshold that no detection reaches: the untrained model's output is then fixed
NO_DETECTIONS = ["MODEL.ROI_HEADS.SCORE_THRESH_TEST", "1.5"]


def write_image(path, offset=0):
    import cv2
    import numpy as np

    gray = ((np.arange(48 * 64).reshape(48, 64) + offset) % 256).astype("uint8")
    image = np.stack([gray, gray, gray], axis=2)
    assert cv2.imwrite(str(path), image)
    return image


def test_no_arguments_prints_top_level_help():
    code, out, err = run_program([])
    assert code is None
    assert out.startswith("usage: apply_net.py [-h] {dump,show} ...\n")
    assert "Apply Net - a tool to print / visualize DensePose results" in out
    assert "Actions:" in out
    assert "Dump model outputs to a file." in out
    assert "Visualize selected entries" in out
    assert err == ""


def test_dump_help_lists_its_options():
    code, out, err = run_program(["dump", "--help"])
    assert code == 0
    assert out.startswith("usage: apply_net.py dump ")
    for text in ["-v, --verbosity", "--opts ...", "--output <dump_file>",
                 "<config>", "<model>", "<input>"]:
        assert text in out
    assert "--min_score" not in out
    assert err == ""


def test_show_help_lists_its_options_and_visualizations():
    code, out, err = run_program(["show", "--help"])
    assert code == 0
    assert out.startswith("usage: apply_net.py show ")
    for text in ["-v, --verbosity", "--opts ...", "--min_score <score>",
                 "--nms_thresh <threshold>", "--texture_atlas <texture_atlas>",
                 "--texture_atlases_map <texture_atlases_map>", "--output <image_file>",
                 "<visualizations>"]:
        assert text in out
    joined = "".join(line.strip() for line in out.splitlines())
    assert "[bbox,dp_contour,dp_cse_texture,dp_iuv_texture,dp_segm,dp_u,dp_v,dp_vertex]" in joined
    assert err == ""


def test_dump_without_positionals_is_a_usage_error():
    code, out, err = run_program(["dump"])
    assert code == 2
    assert out == ""
    assert "the following arguments are required: <config>, <model>, <input>" in err


def test_show_requires_visualizations():
    code, out, err = run_program(["show", "cfg.yaml", "model.pkl", "input.png"])
    assert code == 2
    assert "the following arguments are required: <visualizations>" in err


@pytest.mark.parametrize("option", ["--min_score", "--nms_thresh"])
def test_show_rejects_non_float_threshold(option):
    code, out, err = run_program(["show", "cfg.yaml", "model.pkl", "in.png", "bbox", option, "abc"])
    assert code == 2
    assert "argument %s: invalid float value: 'abc'" % option in err


def test_unknown_action_is_a_usage_error():
    code, out, err = run_program(["frobnicate"])
    assert code == 2
    assert "invalid choice: 'frobnicate'" in err


def test_dump_rejects_unknown_option(tmp_path):
    code, out, err = run_program(["dump", "--min_score", "0.5", "cfg.yaml", "model.pkl", "in.png"])
    assert code == 2
    assert "--min_score" in err


def test_missing_config_file_fails_before_any_output(tmp_path):
    missing = tmp_path / "missing.yaml"
    output = tmp_path / "out.pkl"
    with pytest.raises(AssertionError) as info:
        run_program(["dump", missing, "", tmp_path, "--output", output])
    assert str(missing) in str(info.value)
    assert not output.exists()


def test_dump_warns_and_writes_nothing_without_input_images(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    output = tmp_path / "out.pkl"
    code, out, err = run_program(["dump", config_path(), "", empty, "--output", output] + SMALL)
    assert code is None
    assert "No input images for %s" % empty in out
    assert "WARNING" in out
    assert "Loading config from" not in out  # info lines need -v
    assert not output.exists()
    # a pattern that matches no file is an empty input too
    code, out, err = run_program(
        ["dump", config_path(), "", str(tmp_path / "*.jpg"), "--output", output] + SMALL
    )
    assert code is None
    assert "No input images for %s" % (tmp_path / "*.jpg") in out
    assert not output.exists()


def test_dump_writes_one_entry_per_image_of_a_directory(tmp_path):
    import torch

    images = tmp_path / "images"
    images.mkdir()
    write_image(images / "a.png")
    write_image(images / "b.png", offset=7)
    (images / "nested").mkdir()  # directories inside the input are not inputs
    output = tmp_path / "made" / "by" / "dump" / "results.pkl"
    code, out, err = run_program(
        ["dump", config_path(), "", images, "-v", "--output", output] + SMALL + NO_DETECTIONS
    )
    assert code is None
    # -v shows the info lines
    assert "Loading config from %s" % config_path() in out
    assert "Loading data from %s" % images in out
    assert "Processing %s" % (images / "a.png") in out
    assert "Processing %s" % (images / "b.png") in out
    assert "Output saved to %s" % output in out
    assert output.is_file()
    with open(output, "rb") as stream:
        results = torch.load(stream, weights_only=False)
    assert isinstance(results, list)
    assert sorted(entry["file_name"] for entry in results) == [
        str(images / "a.png"),
        str(images / "b.png"),
    ]
    for entry in results:
        assert {"file_name", "scores", "pred_boxes_XYXY"} <= set(entry)
        assert tuple(entry["scores"].shape) == (0,)
        assert tuple(entry["pred_boxes_XYXY"].shape) == (0, 4)
        assert entry["scores"].device.type == "cpu"
        assert entry["pred_boxes_XYXY"].device.type == "cpu"


def test_show_numbers_its_output_images(tmp_path):
    import cv2

    images = tmp_path / "images"
    images.mkdir()
    originals = [write_image(images / "a.png"), write_image(images / "b.png", offset=7)]
    output = tmp_path / "vis" / "out.png"
    code, out, err = run_program(
        ["show", config_path(), "", str(images / "*.png"), "bbox,dp_contour", "-v",
         "--min_score", "1.5", "--nms_thresh", "0.3", "--output", output] + SMALL
    )
    assert code is None
    assert sorted(os.listdir(str(tmp_path / "vis"))) == ["out.0001.png", "out.0002.png"]
    assert "Output saved to %s" % (tmp_path / "vis" / "out.0001.png") in out
    assert "Output saved to %s" % (tmp_path / "vis" / "out.0002.png") in out
    shown = [cv2.imread(str(tmp_path / "vis" / name)) for name in ["out.0001.png", "out.0002.png"]]
    for image in shown:
        assert image.shape == (48, 64, 3)
    # no detection reaches a score of 1.5: each output is its gray input with nothing drawn,
    # in the order the inputs were read
    matches = sorted(
        [index for index, original in enumerate(originals) if (image == original).all()]
        for image in shown
    )
    assert matches == [[0], [1]]


def test_show_fails_on_unknown_visualization(tmp_path):
    image = tmp_path / "a.png"
    write_image(image)
    output = tmp_path / "out.png"
    with pytest.raises(KeyError):
        run_program(["show", config_path(), "", image, "nope", "--output", output] + SMALL)
    assert sorted(os.listdir(str(tmp_path))) == ["a.png"]


def test_show_reads_the_texture_atlas_file(tmp_path):
    image = tmp_path / "a.png"
    write_image(image)
    output = tmp_path / "out.png"
    with pytest.raises(FileNotFoundError):
        run_program(
            ["show", config_path(), "", image, "dp_iuv_texture", "--texture_atlas",
             tmp_path / "missing_atlas.png", "--output", output] + SMALL
        )
    assert sorted(os.listdir(str(tmp_path))) == ["a.png"]


def test_show_parses_the_texture_atlases_map_as_json(tmp_path):
    image = tmp_path / "a.png"
    write_image(image)
    output = tmp_path / "out.png"
    with pytest.raises(ValueError):
        run_program(
            ["show", config_path(), "", image, "dp_cse_texture", "--texture_atlases_map",
             "{not json", "--output", output] + SMALL
        )
    assert sorted(os.listdir(str(tmp_path))) == ["a.png"]
