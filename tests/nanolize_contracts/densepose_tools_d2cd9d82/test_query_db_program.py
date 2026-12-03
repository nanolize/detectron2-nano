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
        if os.path.isfile(os.path.join(path, "query_db.py")):
            return path
    raise RuntimeError("projects/DensePose not found")


# One stream for the whole file: the program's logger keeps the standard output
# it met first, as it does in the one process a user runs it in.
STDOUT = io.StringIO()


def run_program(args):
    """Run the program as ``python query_db.py <args>`` and return (exit code, stdout, stderr)."""
    directory = find_densepose_dir()
    old_argv = sys.argv
    old_path = list(sys.path)
    err = io.StringIO()
    start = len(STDOUT.getvalue())
    code = None
    sys.argv = ["query_db.py"] + [str(a) for a in args]
    sys.path.insert(0, directory)
    try:
        with contextlib.redirect_stdout(STDOUT), contextlib.redirect_stderr(err):
            try:
                runpy.run_path(os.path.join(directory, "query_db.py"), run_name="__main__")
            except SystemExit as exc:
                code = exc.code
    finally:
        sys.argv = old_argv
        sys.path[:] = old_path
    return code, STDOUT.getvalue()[start:], err.getvalue()


@pytest.fixture(autouse=True)
def fixed_terminal_width(monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")


DATASET = "nanolize_densepose_tools_query_db_entries"


def write_image(path):
    import cv2
    import numpy as np

    gray = (np.arange(48 * 64).reshape(48, 64) % 256).astype("uint8")
    image = np.stack([gray, gray, gray], axis=2)
    assert cv2.imwrite(str(path), image)
    return image


@pytest.fixture
def dataset(tmp_path):
    from detectron2.data import DatasetCatalog

    image = tmp_path / "a.png"
    write_image(image)
    entries = [
        {"file_name": str(image), "image_id": number, "split": split, "annotations": []}
        for number, split in [(1, "train"), (2, "val"), (3, "train"), (4, "val")]
    ]
    DatasetCatalog.register(DATASET, lambda: entries)
    yield entries
    DatasetCatalog.remove(DATASET)


def line_of(entry):
    return "{'annotations': [], 'file_name': %r, 'image_id': %d, 'split': %r}" % (
        entry["file_name"], entry["image_id"], entry["split"])


def test_no_arguments_prints_top_level_help():
    code, out, err = run_program([])
    assert code is None
    assert out.startswith("usage: query_db.py [-h] {print,show} ...\n")
    assert "Query DB - a tool to print / visualize data from a database" in out
    assert "Output selected entries to stdout." in out
    assert "Visualize selected entries" in out
    assert err == ""


def test_print_help_lists_its_options():
    code, out, err = run_program(["print", "--help"])
    assert code == 0
    assert out.startswith("usage: query_db.py print ")
    for text in ["-v, --verbosity", "--max-entries N", "<dataset>", "<selector>"]:
        assert text in out
    assert "--output" not in out
    assert err == ""


def test_show_help_lists_its_options_and_visualizations():
    code, out, err = run_program(["show", "--help"])
    assert code == 0
    assert out.startswith("usage: query_db.py show ")
    for text in ["-v, --verbosity", "--max-entries N", "--output <image_file>",
                 "<visualizations>", "[bbox,dp_i,dp_pts,dp_segm,dp_u,dp_v]"]:
        assert text in out
    assert err == ""


def test_print_without_positionals_is_a_usage_error():
    code, out, err = run_program(["print"])
    assert code == 2
    assert out == ""
    assert "the following arguments are required: <dataset>, <selector>" in err


def test_max_entries_must_be_an_integer():
    code, out, err = run_program(["print", "some_dataset", "*", "--max-entries", "x"])
    assert code == 2
    assert "argument --max-entries: invalid int value: 'x'" in err


def test_print_rejects_output_option():
    code, out, err = run_program(["print", "some_dataset", "*", "--output", "x.png"])
    assert code == 2
    assert "--output" in err


def test_print_all_entries(dataset):
    code, out, err = run_program(["print", DATASET, "*"])
    assert code is None
    assert out.splitlines() == [line_of(entry) for entry in dataset]


def test_print_selects_by_value_range_and_type(dataset):
    code, out, err = run_program(["print", DATASET, "image_id:int=3"])
    assert out.splitlines() == [line_of(dataset[2])]
    code, out, err = run_program(["print", DATASET, "image_id:int=2-3"])
    assert out.splitlines() == [line_of(dataset[1]), line_of(dataset[2])]
    # without a type the value is compared as a string
    code, out, err = run_program(["print", DATASET, "split=val"])
    assert out.splitlines() == [line_of(dataset[1]), line_of(dataset[3])]
    code, out, err = run_program(["print", DATASET, "image_id=3"])
    assert out == ""
    # all the constraints of a selector must hold
    code, out, err = run_program(["print", DATASET, "split=val,image_id:int=3-4"])
    assert out.splitlines() == [line_of(dataset[3])]


def test_max_entries_limits_the_entries_read(dataset):
    code, out, err = run_program(["print", DATASET, "*", "--max-entries", "2"])
    assert out.splitlines() == [line_of(dataset[0]), line_of(dataset[1])]
    # the limit counts entries read, not entries selected
    code, out, err = run_program(["print", DATASET, "image_id:int=4", "--max-entries", "3"])
    assert out == ""
    code, out, err = run_program(["print", DATASET, "image_id:int=4", "--max-entries", "4"])
    assert out.splitlines() == [line_of(dataset[3])]
    code, out, err = run_program(["print", DATASET, "*", "--max-entries", "0"])
    assert out == ""
    code, out, err = run_program(["print", DATASET, "*", "--max-entries", "9"])
    assert out.splitlines() == [line_of(entry) for entry in dataset]


def test_verbosity_adds_the_loading_lines(dataset):
    code, out, err = run_program(["print", DATASET, "image_id:int=1", "-v"])
    assert "Loading dataset %s" % DATASET in out
    assert "Loaded dataset %s in " % DATASET in out
    assert out.splitlines()[-1] == line_of(dataset[0])
    # and a run without -v is quiet again
    code, out, err = run_program(["print", DATASET, "image_id:int=1"])
    assert out.splitlines() == [line_of(dataset[0])]


@pytest.mark.parametrize(
    "selector, reason",
    [("foo", "should have format <field>=<value_or_range>!"), ("=3", "field name is empty!")],
)
def test_invalid_selector_is_refused(dataset, selector, reason):
    with pytest.raises(ValueError) as info:
        run_program(["print", DATASET, selector])
    assert str(info.value) == 'Invalid field selector specifier: "%s", %s' % (selector, reason)


def test_unregistered_dataset_is_refused():
    with pytest.raises(KeyError) as info:
        run_program(["print", "nanolize_densepose_tools_no_such_dataset", "*"])
    assert "nanolize_densepose_tools_no_such_dataset" in str(info.value)


def test_show_writes_a_numbered_image_per_selected_entry(dataset, tmp_path):
    import cv2

    image = cv2.imread(dataset[0]["file_name"])
    out_dir = tmp_path / "shown"
    out_dir.mkdir()
    code, out, err = run_program(
        ["show", DATASET, "image_id:int=2-4", "bbox", "-v", "--output", out_dir / "o.png"]
    )
    assert code is None
    names = ["o.0001.png", "o.0002.png", "o.0003.png"]
    assert sorted(os.listdir(str(out_dir))) == names
    for name in names:
        assert "Output saved to %s" % (out_dir / name) in out
        shown = cv2.imread(str(out_dir / name))
        # entries without annotations: the gray image, nothing drawn on it
        assert shown.shape == (48, 64, 3)
        assert (shown == image).all()


def test_show_with_max_entries_and_no_match_writes_nothing(dataset, tmp_path):
    out_dir = tmp_path / "shown"
    out_dir.mkdir()
    code, out, err = run_program(
        ["show", DATASET, "*", "bbox,dp_pts", "--max-entries", "1", "--output", out_dir / "o.png"]
    )
    assert sorted(os.listdir(str(out_dir))) == ["o.0001.png"]
    code, out, err = run_program(
        ["show", DATASET, "image_id:int=9", "bbox", "--output", out_dir / "none.png"]
    )
    assert sorted(os.listdir(str(out_dir))) == ["o.0001.png"]


def test_show_fails_on_unknown_visualization(dataset, tmp_path):
    out_dir = tmp_path / "shown"
    out_dir.mkdir()
    with pytest.raises(KeyError):
        run_program(["show", DATASET, "*", "nope", "--output", out_dir / "o.png"])
    assert os.listdir(str(out_dir)) == []
