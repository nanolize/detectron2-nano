"""Path helpers of DensePose data: is_relative_local_path and maybe_prepend_base_path."""

import os
import sys

import pytest

try:
    import densepose  # noqa: F401
except ImportError:  # the DensePose project is not installed: take it from the repository
    REPOSITORY = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
    )
    sys.path.insert(0, os.path.join(REPOSITORY, "projects", "DensePose"))
    sys.path.append(REPOSITORY)

import densepose.data  # noqa: E402
import densepose.data.utils  # noqa: E402
from densepose.data import is_relative_local_path  # noqa: E402

PREPEND_FUNCTIONS = ["package", "utils"]


def prepend(which, base_path, path):
    # the same helper is public under densepose.data and densepose.data.utils
    if which == "package":
        return densepose.data.maybe_prepend_base_path(base_path, path)
    return densepose.data.utils.maybe_prepend_base_path(base_path, path)


@pytest.mark.parametrize(
    "path",
    [
        "a",
        "a.json",
        "coco/annotations/densepose_train2014.json",
        "./a",
        "../a/b",
        "a/",
        "a:/b",
        "a:b",
        "a//b",
        "with space/file name.txt",
    ],
)
def test_relative_local_paths_are_recognized(path):
    assert is_relative_local_path(path) is True


def test_empty_path_is_relative_local():
    assert is_relative_local_path("") is True


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/a",
        "/abs/dir/file.json",
        "//double/slash",
    ],
)
def test_absolute_paths_are_not_relative_local(path):
    assert is_relative_local_path(path) is False


@pytest.mark.parametrize(
    "path",
    [
        "https://dl.fbaipublicfiles.com/densepose/data/",
        "http://host/file.json",
        "s3://bucket/key",
        "file:///abs/file",
        "://",
        "a://",
        "://a",
        "dir/sub://x",
    ],
)
def test_paths_with_a_scheme_separator_are_not_relative_local(path):
    assert is_relative_local_path(path) is False


def test_scheme_separator_needs_colon_and_two_slashes():
    # one side of the branch each: "://" is the mark of a non-local path, ":/" is not
    assert is_relative_local_path("proto:/x") is True
    assert is_relative_local_path("proto://x") is False


@pytest.mark.parametrize("which", PREPEND_FUNCTIONS)
def test_prepend_joins_base_and_relative_path(which):
    assert prepend(which, "datasets", "coco/train2014") == "datasets/coco/train2014"
    assert prepend(which, "/data/root", "a.json") == "/data/root/a.json"
    assert prepend(which, "base", "./a") == "base/./a"
    assert prepend(which, "base", "../a") == "base/../a"


@pytest.mark.parametrize("which", PREPEND_FUNCTIONS)
def test_prepend_does_not_double_a_trailing_separator(which):
    assert prepend(which, "datasets/", "coco/train2014") == "datasets/coco/train2014"


@pytest.mark.parametrize("which", PREPEND_FUNCTIONS)
def test_prepend_with_url_base(which):
    result = prepend(which, "https://dl.fbaipublicfiles.com/densepose/data/", "SMPL_subdiv.mat")
    assert result == "https://dl.fbaipublicfiles.com/densepose/data/SMPL_subdiv.mat"
    assert prepend(which, "https://host/data", "f.mat") == "https://host/data/f.mat"


@pytest.mark.parametrize("which", PREPEND_FUNCTIONS)
@pytest.mark.parametrize(
    "path",
    ["a", "coco/annotations/x.json", "", "/abs/x.json", "https://host/x.json", "s3://bucket/x"],
)
def test_prepend_without_base_returns_path_unchanged(which, path):
    assert prepend(which, None, path) == path


@pytest.mark.parametrize("which", PREPEND_FUNCTIONS)
@pytest.mark.parametrize(
    "path",
    ["/abs/x.json", "/", "https://host/x.json", "s3://bucket/x", "file:///abs/x", "://"],
)
def test_prepend_leaves_absolute_and_remote_paths_unchanged(which, path):
    assert prepend(which, "datasets", path) == path
    assert prepend(which, "/other/root", path) == path
    assert prepend(which, "https://host/base/", path) == path


@pytest.mark.parametrize("which", PREPEND_FUNCTIONS)
def test_prepend_with_empty_base_gives_the_path(which):
    # an empty base is not None: it is joined, and joining it adds nothing
    assert prepend(which, "", "a/b.json") == "a/b.json"


@pytest.mark.parametrize("which", PREPEND_FUNCTIONS)
def test_prepend_with_empty_path_gives_base_with_separator(which):
    assert prepend(which, "datasets", "") == "datasets/"
    assert prepend(which, "datasets/", "") == "datasets/"


@pytest.mark.parametrize("which", PREPEND_FUNCTIONS)
def test_prepend_result_is_str_and_no_longer_relative_for_absolute_base(which):
    result = prepend(which, "/data", "a")
    assert isinstance(result, str)
    assert result == "/data/a"
    assert is_relative_local_path(result) is False
    # with a relative base the result stays relative, and is prefixed again by a second call
    once = prepend(which, "x", "a")
    assert once == "x/a"
    assert is_relative_local_path(once) is True
    assert prepend(which, "y", once) == "y/x/a"
    # a second call on a path made absolute changes nothing
    assert prepend(which, "y", result) == "/data/a"


def test_both_public_names_agree():
    cases = [
        (None, "a"),
        ("datasets", "a/b"),
        ("datasets", "/a/b"),
        ("datasets", "http://h/a"),
        ("", "a"),
        ("datasets", ""),
    ]
    expected = ["a", "datasets/a/b", "/a/b", "http://h/a", "a", "datasets/"]
    assert [densepose.data.maybe_prepend_base_path(b, p) for b, p in cases] == expected
    assert [densepose.data.utils.maybe_prepend_base_path(b, p) for b, p in cases] == expected
