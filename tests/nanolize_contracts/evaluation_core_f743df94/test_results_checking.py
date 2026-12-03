"""print_csv_format and verify_results."""

import logging
import pytest
from collections import OrderedDict

from detectron2.config import CfgNode, get_cfg
from detectron2.evaluation import print_csv_format, verify_results


def copypaste_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("copypaste")]


def cfg_expecting(expected_results):
    return CfgNode({"TEST": {"EXPECTED_RESULTS": expected_results}})


# ---------------------------------------------------------------- print_csv_format


def test_print_csv_format_logs_three_lines_per_task(caplog):
    results = OrderedDict(
        [
            ("bbox", OrderedDict([("AP", 38.123456), ("AP50", 60), ("APs", 0.00005)])),
            ("segm", OrderedDict([("AP", 35.25), ("AP75", -1.0)])),
        ]
    )
    with caplog.at_level(logging.INFO):
        assert print_csv_format(results) is None
    assert copypaste_lines(caplog) == [
        "copypaste: Task: bbox",
        "copypaste: AP,AP50,APs",
        "copypaste: 38.1235,60.0000,0.0001",
        "copypaste: Task: segm",
        "copypaste: AP,AP75",
        "copypaste: 35.2500,-1.0000",
    ]
    assert {r.levelno for r in caplog.records if r.getMessage().startswith("copypaste")} == {
        logging.INFO
    }


def test_print_csv_format_leaves_out_per_category_metrics(caplog):
    results = {
        "bbox": OrderedDict([("AP", 1.5), ("AP-person", 2.5), ("AP50", 3.5), ("AP-car", 4.5)])
    }
    with caplog.at_level(logging.INFO):
        print_csv_format(results)
    assert copypaste_lines(caplog) == [
        "copypaste: Task: bbox",
        "copypaste: AP,AP50",
        "copypaste: 1.5000,3.5000",
    ]


def test_print_csv_format_task_with_only_category_metrics_or_none(caplog):
    results = OrderedDict([("bbox", {"AP-person": 2.5}), ("segm", {})])
    with caplog.at_level(logging.INFO):
        print_csv_format(results)
    assert copypaste_lines(caplog) == [
        "copypaste: Task: bbox",
        "copypaste: ",
        "copypaste: ",
        "copypaste: Task: segm",
        "copypaste: ",
        "copypaste: ",
    ]


def test_print_csv_format_non_mapping_task_value(caplog):
    results = OrderedDict([("AP", 3.5), ("name", "abc"), ("bbox", {"AP": 2}), ("n", 7)])
    with caplog.at_level(logging.INFO):
        print_csv_format(results)
    assert copypaste_lines(caplog) == [
        "copypaste: AP=3.5",
        "copypaste: name=abc",
        "copypaste: Task: bbox",
        "copypaste: AP",
        "copypaste: 2.0000",
        "copypaste: n=7",
    ]


def test_print_csv_format_single_metric_and_special_values(caplog):
    results = {"sem_seg": OrderedDict([("mIoU", float("nan")), ("fwIoU", 100), ("pACC", 99.99996)])}
    with caplog.at_level(logging.INFO):
        print_csv_format(results)
    assert copypaste_lines(caplog) == [
        "copypaste: Task: sem_seg",
        "copypaste: mIoU,fwIoU,pACC",
        "copypaste: nan,100.0000,100.0000",
    ]


def test_print_csv_format_empty_results_logs_nothing(caplog):
    with caplog.at_level(logging.INFO):
        assert print_csv_format({}) is None
        assert print_csv_format(OrderedDict()) is None
    assert copypaste_lines(caplog) == []


def test_print_csv_format_rejects_non_mapping_results(caplog):
    with caplog.at_level(logging.INFO):
        with pytest.raises(AssertionError):
            print_csv_format([("bbox", {"AP": 1.0})])
        with pytest.raises(AssertionError):
            print_csv_format("bbox")
    assert copypaste_lines(caplog) == []


def test_print_csv_format_repeated_calls_log_again(caplog):
    with caplog.at_level(logging.INFO):
        print_csv_format({"bbox": {"AP": 1}})
        print_csv_format({"bbox": {"AP": 2}})
    assert copypaste_lines(caplog) == [
        "copypaste: Task: bbox",
        "copypaste: AP",
        "copypaste: 1.0000",
        "copypaste: Task: bbox",
        "copypaste: AP",
        "copypaste: 2.0000",
    ]


# ---------------------------------------------------------------- verify_results


def verification_messages(caplog):
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if "erification" in r.getMessage() or "Results: " in r.getMessage()
    ]


def test_verify_results_without_expectations_passes_silently(caplog):
    cfg = get_cfg()
    assert len(cfg.TEST.EXPECTED_RESULTS) == 0
    with caplog.at_level(logging.INFO):
        assert verify_results(cfg, {"bbox": {"AP": 1.0}}) is True
        assert verify_results(cfg, {}) is True
        assert verify_results(cfg_expecting([]), {"bbox": {"AP": float("nan")}}) is True
    assert verification_messages(caplog) == []


def test_verify_results_passes_within_tolerance(caplog):
    cfg = cfg_expecting([["bbox", "AP", 38.5, 0.5], ["segm", "AP", 35.0, 1.0]])
    results = {"bbox": {"AP": 38.75, "AP50": 1.0}, "segm": {"AP": 34.25}, "other": {"x": 0}}
    with caplog.at_level(logging.INFO):
        assert verify_results(cfg, results) is True
    assert verification_messages(caplog) == [(logging.INFO, "Results verification passed.")]


@pytest.mark.parametrize("actual", [38.0, 39.0, 38.5, 38.25])
def test_verify_results_difference_equal_to_tolerance_passes(actual):
    cfg = cfg_expecting([["bbox", "AP", 38.5, 0.5]])
    assert verify_results(cfg, {"bbox": {"AP": actual}}) is True


@pytest.mark.parametrize(
    "actual", [39.25, 37.75, 0.0, -38.5, float("nan"), float("inf"), float("-inf")]
)
def test_verify_results_exits_when_metric_is_off_or_not_finite(actual):
    cfg = cfg_expecting([["bbox", "AP", 38.5, 0.5]])
    with pytest.raises(SystemExit) as excinfo:
        verify_results(cfg, {"bbox": {"AP": actual}})
    assert excinfo.value.code == 1


def test_verify_results_zero_tolerance():
    cfg = cfg_expecting([["bbox", "AP", 38.5, 0.0]])
    assert verify_results(cfg, {"bbox": {"AP": 38.5}}) is True
    with pytest.raises(SystemExit) as excinfo:
        verify_results(cfg, {"bbox": {"AP": 38.625}})
    assert excinfo.value.code == 1


def test_verify_results_failure_is_logged_as_error(caplog):
    cfg = cfg_expecting([["bbox", "AP", 38.5, 0.5]])
    with caplog.at_level(logging.INFO):
        with pytest.raises(SystemExit) as excinfo:
            verify_results(cfg, {"bbox": {"AP": 39.25}})
    assert excinfo.value.code == 1
    assert verification_messages(caplog) == [
        (logging.ERROR, "Result verification failed!"),
        (logging.ERROR, "Expected Results: [['bbox', 'AP', 38.5, 0.5]]"),
        (logging.ERROR, "Actual Results: {'bbox': {'AP': 39.25}}"),
    ]


def test_verify_results_missing_or_none_metric_fails():
    cfg = cfg_expecting([["bbox", "AP50", 60.0, 5.0]])
    with pytest.raises(SystemExit) as excinfo:
        verify_results(cfg, {"bbox": {"AP": 60.0}})
    assert excinfo.value.code == 1
    with pytest.raises(SystemExit) as excinfo:
        verify_results(cfg, {"bbox": {"AP50": None}})
    assert excinfo.value.code == 1
    with pytest.raises(SystemExit) as excinfo:
        verify_results(cfg, {"bbox": {}})
    assert excinfo.value.code == 1


def test_verify_results_missing_task_raises_key_error():
    cfg = cfg_expecting([["segm", "AP", 35.0, 1.0]])
    with pytest.raises(KeyError):
        verify_results(cfg, {"bbox": {"AP": 35.0}})


def test_verify_results_one_failing_expectation_among_many_fails():
    cfg = cfg_expecting(
        [["bbox", "AP", 38.5, 0.5], ["segm", "AP", 35.0, 1.0], ["bbox", "AP50", 60.0, 2.0]]
    )
    good = {"bbox": {"AP": 38.5, "AP50": 61.0}, "segm": {"AP": 35.5}}
    assert verify_results(cfg, good) is True
    for bad in (
        {"bbox": {"AP": 40.0, "AP50": 61.0}, "segm": {"AP": 35.5}},
        {"bbox": {"AP": 38.5, "AP50": 61.0}, "segm": {"AP": 37.0}},
        {"bbox": {"AP": 38.5, "AP50": 50.0}, "segm": {"AP": 35.5}},
    ):
        with pytest.raises(SystemExit) as excinfo:
            verify_results(cfg, bad)
        assert excinfo.value.code == 1
    # a failed verification leaves no state behind: good results pass again
    assert verify_results(cfg, good) is True
