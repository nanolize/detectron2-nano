import logging
import os
import re

import pytest

from detectron2.utils.file_io import PathHandler, PathManager
from detectron2.utils.logger import (
    log_every_n,
    log_every_n_seconds,
    log_first_n,
    setup_logger,
)

STAMP = r"\d\d/\d\d \d\d:\d\d:\d\d"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def read_text(path):
    with PathManager.open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def flush(logger):
    for handler in logger.handlers:
        handler.flush()


# ---------------------------------------------------------------- setup_logger


def test_setup_logger_returns_debug_logger_without_propagation(capsys):
    logger = setup_logger(name="nzrt_basic", color=False)
    assert isinstance(logger, logging.Logger)
    assert logger.name == "nzrt_basic"
    assert logger.level == logging.DEBUG
    assert logger.propagate is False

    logger.debug("dbg message")
    logger.info("hello %s", "world")
    logger.warning("careful")
    out = capsys.readouterr().out
    lines = out.split("\n")
    assert len(lines) == 4 and lines[3] == ""
    assert re.fullmatch(r"\[" + STAMP + r"\] nzrt_basic DEBUG: dbg message", lines[0])
    assert re.fullmatch(r"\[" + STAMP + r"\] nzrt_basic INFO: hello world", lines[1])
    assert re.fullmatch(r"\[" + STAMP + r"\] nzrt_basic WARNING: careful", lines[2])


def test_setup_logger_same_arguments_twice_adds_no_second_handler(capsys):
    first = setup_logger(name="nzrt_twice", color=False)
    second = setup_logger(name="nzrt_twice", color=False)
    assert first.name == second.name == "nzrt_twice"
    second.info("only once")
    out = capsys.readouterr().out
    assert out.count("only once") == 1
    assert len(out.splitlines()) == 1


def test_setup_logger_enable_propagation_and_no_stdout(capsys, caplog):
    logger = setup_logger(name="nzrt_prop", enable_propagation=True, configure_stdout=False)
    assert logger.propagate is True
    with caplog.at_level(logging.DEBUG):
        logger.info("to the parent")
    assert [r.getMessage() for r in caplog.records if r.name == "nzrt_prop"] == ["to the parent"]
    # nothing was configured for stdout
    assert capsys.readouterr().out == ""


def test_setup_logger_nonzero_rank_does_not_print_to_stdout(capsys):
    logger = setup_logger(None, 1, name="nzrt_rank_stdout", color=False)
    logger.error("silent on workers")
    assert capsys.readouterr().out == ""


def test_setup_logger_color_format_abbreviates_root_name_and_prefixes_levels(capsys):
    setup_logger(name="nzrtlong", abbrev_name="nz")
    child = logging.getLogger("nzrtlong.sub.mod")
    child.info("an info")
    child.warning("a warning")
    child.error("an error")
    child.critical("a critical")
    out = ANSI.sub("", capsys.readouterr().out)
    lines = out.split("\n")
    assert len(lines) == 5 and lines[4] == ""
    assert re.fullmatch(r"\[" + STAMP + r" nz\.sub\.mod\]: an info", lines[0])
    assert re.fullmatch(r"WARNING \[" + STAMP + r" nz\.sub\.mod\]: a warning", lines[1])
    assert re.fullmatch(r"ERROR \[" + STAMP + r" nz\.sub\.mod\]: an error", lines[2])
    assert re.fullmatch(r"ERROR \[" + STAMP + r" nz\.sub\.mod\]: a critical", lines[3])


def test_setup_logger_empty_abbreviation_drops_root_name(capsys):
    setup_logger(name="nzrtdrop", abbrev_name="")
    logging.getLogger("nzrtdrop.engine").info("short")
    out = ANSI.sub("", capsys.readouterr().out)
    assert re.fullmatch(r"\[" + STAMP + r" engine\]: short\n", out)


def test_setup_logger_default_abbreviation_is_d2_only_for_detectron2(capsys):
    setup_logger()
    setup_logger(name="nzrtkeep")
    logging.getLogger("detectron2.nzrt_child").info("from d2")
    logging.getLogger("nzrtkeep.child").info("kept")
    out = ANSI.sub("", capsys.readouterr().out)
    lines = out.split("\n")
    assert len(lines) == 3 and lines[2] == ""
    assert re.fullmatch(r"\[" + STAMP + r" d2\.nzrt_child\]: from d2", lines[0])
    assert re.fullmatch(r"\[" + STAMP + r" nzrtkeep\.child\]: kept", lines[1])
    # leave the shared detectron2 logger without the handler of this test's stdout
    root = logging.getLogger("detectron2")
    for handler in list(root.handlers):
        root.removeHandler(handler)


def test_setup_logger_directory_output_writes_log_txt(tmp_path, capsys):
    out_dir = tmp_path / "nested" / "out"
    logger = setup_logger(str(out_dir), name="nzrt_dir", color=False)
    logger.info("first line")
    logger.getChild("part").warning("second line")
    flush(logger)

    path = str(out_dir / "log.txt")
    assert PathManager.isfile(path)
    assert PathManager.ls(str(out_dir)) == ["log.txt"]
    lines = read_text(path).split("\n")
    assert len(lines) == 3 and lines[2] == ""
    assert re.fullmatch(r"\[" + STAMP + r"\] nzrt_dir INFO: first line", lines[0])
    assert re.fullmatch(r"\[" + STAMP + r"\] nzrt_dir\.part WARNING: second line", lines[1])
    # the same lines went to stdout
    printed = capsys.readouterr().out.split("\n")
    assert printed == lines


@pytest.mark.parametrize("filename", ["run.txt", "run.log"])
def test_setup_logger_txt_or_log_output_is_taken_as_file_name(tmp_path, filename):
    target = tmp_path / "logs" / filename
    logger_name = "nzrt_file_" + filename.replace(".", "_")
    logger = setup_logger(str(target), name=logger_name, color=False, configure_stdout=False)
    logger.info("into the file")
    flush(logger)
    assert PathManager.ls(str(tmp_path / "logs")) == [filename]
    assert re.fullmatch(
        r"\[" + STAMP + r"\] " + logger_name + r" INFO: into the file\n", read_text(str(target))
    )


def test_setup_logger_rank_suffix_on_log_file(tmp_path, capsys):
    logger = setup_logger(str(tmp_path / "ranked"), 3, name="nzrt_rank3", color=False)
    logger.info("worker line")
    flush(logger)
    assert PathManager.ls(str(tmp_path / "ranked")) == ["log.txt.rank3"]
    text = read_text(str(tmp_path / "ranked" / "log.txt.rank3"))
    assert re.fullmatch(r"\[" + STAMP + r"\] nzrt_rank3 INFO: worker line\n", text)
    assert capsys.readouterr().out == ""

    named = setup_logger(str(tmp_path / "ranked" / "x.log"), 2, name="nzrt_rank2", color=False)
    named.info("other worker")
    flush(named)
    assert sorted(PathManager.ls(str(tmp_path / "ranked"))) == ["log.txt.rank3", "x.log.rank2"]


def test_setup_logger_two_loggers_share_one_file_and_append(tmp_path):
    target = str(tmp_path / "shared.log")
    with PathManager.open(target, "w", encoding="utf-8", newline="") as f:
        f.write("existing\n")
    one = setup_logger(target, name="nzrt_share_one", color=False, configure_stdout=False)
    two = setup_logger(target, name="nzrt_share_two", color=False, configure_stdout=False)
    one.info("a")
    two.info("b")
    one.info("c")
    flush(one)
    flush(two)
    lines = read_text(target).split("\n")
    assert lines[0] == "existing"
    assert [line.split("] ", 1)[1] for line in lines[1:4]] == [
        "nzrt_share_one INFO: a",
        "nzrt_share_two INFO: b",
        "nzrt_share_one INFO: c",
    ]
    assert lines[4:] == [""]


# ---------------------------------------------------------------- log_first_n


def messages(caplog, name):
    return [r.getMessage() for r in caplog.records if r.name == name]


def test_log_first_n_by_caller_logs_only_first_n_calls_of_a_site(caplog):
    with caplog.at_level(logging.DEBUG):
        for i in range(5):
            log_first_n(logging.INFO, "once %d" % i, name="nzrt.first.one")
        for i in range(5):
            log_first_n(logging.WARNING, "thrice %d" % i, n=3, name="nzrt.first.three")
        for i in range(3):
            log_first_n(logging.INFO, "never %d" % i, n=0, name="nzrt.first.zero")
    assert messages(caplog, "nzrt.first.one") == ["once 0"]
    assert messages(caplog, "nzrt.first.three") == ["thrice 0", "thrice 1", "thrice 2"]
    assert messages(caplog, "nzrt.first.zero") == []
    levels = [r.levelno for r in caplog.records if r.name == "nzrt.first.three"]
    assert levels == [logging.WARNING] * 3


def test_log_first_n_by_message_ignores_the_call_site(caplog):
    with caplog.at_level(logging.DEBUG):
        log_first_n(logging.INFO, "nzrt same text", name="nzrt.first.msg", key="message")
        log_first_n(logging.INFO, "nzrt same text", name="nzrt.first.msg", key="message")
        log_first_n(logging.INFO, "nzrt other text", name="nzrt.first.msg", key="message")
        for _ in range(3):
            log_first_n(logging.INFO, "nzrt other text", name="nzrt.first.msg", key="message")
    assert messages(caplog, "nzrt.first.msg") == ["nzrt same text", "nzrt other text"]


def test_log_first_n_by_caller_and_message(caplog):
    with caplog.at_level(logging.DEBUG):
        for text in ["nzrt a", "nzrt b", "nzrt a", "nzrt b", "nzrt c"]:
            log_first_n(logging.INFO, text, name="nzrt.first.both", key=("caller", "message"))
        # the same message from another call site is a new key
        log_first_n(logging.INFO, "nzrt a", name="nzrt.first.both", key=("caller", "message"))
    assert messages(caplog, "nzrt.first.both") == ["nzrt a", "nzrt b", "nzrt c", "nzrt a"]


def test_log_first_n_default_logger_is_named_after_calling_module(caplog):
    with caplog.at_level(logging.DEBUG):
        log_first_n(logging.INFO, "nzrt default logger name")
    found = [r for r in caplog.records if r.getMessage() == "nzrt default logger name"]
    assert len(found) == 1
    assert found[0].name == __name__
    assert found[0].levelno == logging.INFO


def test_log_first_n_rejects_empty_key(caplog):
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(AssertionError):
            log_first_n(logging.INFO, "nzrt no key", name="nzrt.first.nokey", key=())
    assert messages(caplog, "nzrt.first.nokey") == []


# ---------------------------------------------------------------- log_every_n


def test_log_every_n_logs_first_call_and_then_every_nth(caplog):
    with caplog.at_level(logging.DEBUG):
        for i in range(1, 8):
            log_every_n(logging.INFO, "three %d" % i, n=3, name="nzrt.every.three")
        for i in range(1, 6):
            log_every_n(logging.INFO, "two %d" % i, n=2, name="nzrt.every.two")
        for i in range(1, 4):
            log_every_n(logging.DEBUG, "one %d" % i, name="nzrt.every.one")
    assert messages(caplog, "nzrt.every.three") == ["three 1", "three 4", "three 7"]
    assert messages(caplog, "nzrt.every.two") == ["two 1", "two 3", "two 5"]
    assert messages(caplog, "nzrt.every.one") == ["one 1", "one 2", "one 3"]
    assert [r.levelno for r in caplog.records if r.name == "nzrt.every.one"] == [logging.DEBUG] * 3


def test_log_every_n_counts_each_call_site_separately(caplog):
    with caplog.at_level(logging.DEBUG):
        for i in range(1, 4):
            log_every_n(logging.INFO, "site a %d" % i, n=5, name="nzrt.every.sites")
            log_every_n(logging.INFO, "site b %d" % i, n=5, name="nzrt.every.sites")
    assert messages(caplog, "nzrt.every.sites") == ["site a 1", "site b 1"]


def test_log_every_n_default_logger_is_named_after_calling_module(caplog):
    with caplog.at_level(logging.DEBUG):
        log_every_n(logging.WARNING, "nzrt every default name")
    found = [r for r in caplog.records if r.getMessage() == "nzrt every default name"]
    assert [r.name for r in found] == [__name__]
    assert found[0].levelno == logging.WARNING


# ---------------------------------------------------------------- log_every_n_seconds


def test_log_every_n_seconds_suppresses_repeats_within_the_interval(caplog):
    with caplog.at_level(logging.DEBUG):
        for i in range(4):
            log_every_n_seconds(logging.INFO, "slow %d" % i, n=3600, name="nzrt.secs.slow")
    assert messages(caplog, "nzrt.secs.slow") == ["slow 0"]


def test_log_every_n_seconds_zero_interval_logs_every_call(caplog):
    with caplog.at_level(logging.DEBUG):
        for i in range(3):
            log_every_n_seconds(logging.INFO, "always %d" % i, n=0, name="nzrt.secs.zero")
    assert messages(caplog, "nzrt.secs.zero") == ["always 0", "always 1", "always 2"]


def test_log_every_n_seconds_times_each_call_site_separately(caplog):
    with caplog.at_level(logging.DEBUG):
        for i in range(2):
            log_every_n_seconds(logging.INFO, "site a %d" % i, n=3600, name="nzrt.secs.sites")
            log_every_n_seconds(logging.ERROR, "site b %d" % i, n=3600)
    assert messages(caplog, "nzrt.secs.sites") == ["site a 0"]
    assert messages(caplog, __name__) == ["site b 0"]


# ---------------------------------------------------------------- PathManager


def test_path_manager_local_file_round_trip(tmp_path):
    directory = str(tmp_path / "a" / "b")
    assert PathManager.exists(directory) is False
    PathManager.mkdirs(directory)
    PathManager.mkdirs(directory)  # an existing directory is fine
    assert PathManager.isdir(directory) is True
    assert PathManager.isfile(directory) is False
    assert PathManager.ls(directory) == []

    path = os.path.join(directory, "data.txt")
    assert PathManager.exists(path) is False
    with PathManager.open(path, "w", encoding="utf-8", newline="") as f:
        f.write("line one\nline two\n")
    assert PathManager.exists(path) is True
    assert PathManager.isfile(path) is True
    assert PathManager.isdir(path) is False
    assert read_text(path) == "line one\nline two\n"
    with PathManager.open(path, "rb") as f:
        assert f.read() == b"line one\nline two\n"
    with PathManager.open(path, "a", encoding="utf-8", newline="") as f:
        f.write("line three\n")
    assert read_text(path).splitlines() == ["line one", "line two", "line three"]

    assert PathManager.get_local_path(path) == path

    copy = os.path.join(directory, "copy.txt")
    assert PathManager.copy(path, copy) is True
    assert sorted(PathManager.ls(directory)) == ["copy.txt", "data.txt"]
    assert read_text(copy) == read_text(path)

    PathManager.rm(path)
    assert PathManager.exists(path) is False
    assert PathManager.ls(directory) == ["copy.txt"]


def test_path_manager_open_missing_local_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PathManager.open(str(tmp_path / "missing.txt"), "r")


def test_path_manager_only_registers_path_handlers():
    assert isinstance(PathHandler, type)
    with pytest.raises(AssertionError):
        PathManager.register_handler(object())
