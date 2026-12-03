"""Inputs for is_relative_local_path and maybe_prepend_base_path."""

import os
import pathlib
import sys

try:
    import densepose  # noqa: F401
except ImportError:  # the DensePose project is not installed: take it from the repository
    REPOSITORY = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
    )
    sys.path.insert(0, os.path.join(REPOSITORY, "projects", "DensePose"))
    sys.path.append(REPOSITORY)

import densepose.data.utils  # noqa: E402
from densepose.data import is_relative_local_path, maybe_prepend_base_path  # noqa: E402


def scenario_is_relative_bytes_relative_path():
    return is_relative_local_path(b"coco/train2014")


def scenario_is_relative_bytes_absolute_path():
    return is_relative_local_path(b"/coco/train2014")


def scenario_is_relative_bytes_url():
    return is_relative_local_path(b"https://host/file")


def scenario_is_relative_pathlike_relative():
    return is_relative_local_path(pathlib.PurePosixPath("coco/train2014"))


def scenario_is_relative_pathlike_absolute():
    return is_relative_local_path(pathlib.PurePosixPath("/coco/train2014"))


def scenario_is_relative_none():
    return is_relative_local_path(None)


def scenario_is_relative_integer():
    return is_relative_local_path(5)


def scenario_is_relative_dot():
    return [is_relative_local_path("."), is_relative_local_path("..")]


def scenario_is_relative_home_shortcut():
    return is_relative_local_path("~/data/file.json")


def scenario_is_relative_windows_style_path():
    return is_relative_local_path("C:\\data\\file.json")


def scenario_is_relative_scheme_in_the_middle():
    return [is_relative_local_path("a/b://c"), is_relative_local_path("/a/b://c")]


def scenario_is_relative_colon_and_one_slash():
    return [is_relative_local_path(p) for p in ["s3:/bucket", ":/", ":"]]


def scenario_is_relative_whitespace_only():
    return is_relative_local_path(" ")


def scenario_prepend_none_base_and_non_string_path():
    return maybe_prepend_base_path(None, 5)


def scenario_prepend_none_base_and_none_path():
    return maybe_prepend_base_path(None, None)


def scenario_prepend_string_base_and_none_path():
    return maybe_prepend_base_path("datasets", None)


def scenario_prepend_pathlike_base():
    return maybe_prepend_base_path(pathlib.PurePosixPath("datasets"), "coco/train2014")


def scenario_prepend_pathlike_path():
    return maybe_prepend_base_path("datasets", pathlib.PurePosixPath("coco/train2014"))


def scenario_prepend_pathlike_absolute_path():
    return str(maybe_prepend_base_path("datasets", pathlib.PurePosixPath("/coco/train2014")))


def scenario_prepend_bytes_base_and_bytes_path():
    return maybe_prepend_base_path(b"datasets", b"coco/train2014")


def scenario_prepend_string_base_and_bytes_path():
    return maybe_prepend_base_path("datasets", b"coco/train2014")


def scenario_prepend_empty_base_and_empty_path():
    return maybe_prepend_base_path("", "")


def scenario_prepend_base_with_two_trailing_separators():
    return maybe_prepend_base_path("datasets//", "coco")


def scenario_prepend_dot_base():
    return [maybe_prepend_base_path(".", "coco"), maybe_prepend_base_path("..", "coco")]


def scenario_prepend_applied_three_times():
    path = "file.json"
    for base in ["c", "b", "/a"]:
        path = maybe_prepend_base_path(base, path)
    return [path, maybe_prepend_base_path("ignored", path)]


def scenario_prepend_url_base_without_trailing_slash():
    return maybe_prepend_base_path("https://host/data", "SMPL_subdiv.mat")


def scenario_prepend_utils_module_function_same_inputs():
    function = densepose.data.utils.maybe_prepend_base_path
    return [
        function(None, "a"),
        function("base", "a"),
        function("base", "/a"),
        function("base", "s3://a"),
        function("", "a"),
        function("base/", ""),
    ]


def scenario_prepend_base_only_given():
    return maybe_prepend_base_path("datasets")


def scenario_prepend_keyword_arguments():
    return maybe_prepend_base_path(base_path="datasets", path="coco")
