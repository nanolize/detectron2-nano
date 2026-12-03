"""DatasetEvaluator base class and the DatasetEvaluators combinator."""

import pytest
from collections import OrderedDict

from detectron2.evaluation import DatasetEvaluator, DatasetEvaluators


def make_recorder(name, log, result):
    """An evaluator a user would write: it records every call into ``log``."""

    class Recorder(DatasetEvaluator):
        def reset(self):
            log.append((name, "reset"))

        def process(self, inputs, outputs):
            log.append((name, "process", inputs, outputs))

        def evaluate(self):
            log.append((name, "evaluate"))
            return result

    return Recorder()


def make_counter(task):
    """A stateful evaluator: counts the processed samples since the last reset."""
    seen = []

    class Counter(DatasetEvaluator):
        def reset(self):
            del seen[:]

        def process(self, inputs, outputs):
            for input_, output in zip(inputs, outputs):
                seen.append((input_, output))

        def evaluate(self):
            return {task: {"count": len(seen), "sum": sum(o for (i, o) in seen)}}

    return Counter()


def test_base_evaluator_methods_are_noops_returning_none():
    evaluator = DatasetEvaluator()
    assert evaluator.reset() is None
    assert evaluator.process([{"image_id": 1}], [{"instances": 2}]) is None
    assert evaluator.evaluate() is None
    # still nothing accumulated after a second round
    assert evaluator.reset() is None
    assert evaluator.evaluate() is None


def test_dataset_evaluators_is_a_dataset_evaluator():
    assert issubclass(DatasetEvaluators, DatasetEvaluator)
    assert isinstance(DatasetEvaluators([]), DatasetEvaluator)


def test_reset_dispatches_to_every_evaluator_in_order():
    log = []
    combined = DatasetEvaluators(
        [
            make_recorder("a", log, None),
            make_recorder("b", log, None),
            make_recorder("c", log, None),
        ]
    )
    assert combined.reset() is None
    assert log == [("a", "reset"), ("b", "reset"), ("c", "reset")]


def test_process_dispatches_inputs_and_outputs_to_every_evaluator_in_order():
    log = []
    combined = DatasetEvaluators([make_recorder("a", log, None), make_recorder("b", log, None)])
    inputs = [{"image_id": 7}, {"image_id": 8}]
    outputs = [{"score": 0.5}, {"score": 0.25}]
    assert combined.process(inputs, outputs) is None
    assert log == [
        ("a", "process", [{"image_id": 7}, {"image_id": 8}], [{"score": 0.5}, {"score": 0.25}]),
        ("b", "process", [{"image_id": 7}, {"image_id": 8}], [{"score": 0.5}, {"score": 0.25}]),
    ]


def test_evaluate_merges_results_in_evaluator_order():
    log = []
    combined = DatasetEvaluators(
        [
            make_recorder(
                "first", log, {"segm": {"AP": 30.5}, "bbox": {"AP": 40.0, "AP50": 60.25}}
            ),
            make_recorder("second", log, OrderedDict([("sem_seg", {"mIoU": 55.5})])),
            make_recorder("third", log, {"count": 3}),
        ]
    )
    results = combined.evaluate()
    assert isinstance(results, dict)
    assert results == {
        "segm": {"AP": 30.5},
        "bbox": {"AP": 40.0, "AP50": 60.25},
        "sem_seg": {"mIoU": 55.5},
        "count": 3,
    }
    assert list(results.keys()) == ["segm", "bbox", "sem_seg", "count"]
    assert log == [("first", "evaluate"), ("second", "evaluate"), ("third", "evaluate")]


def test_evaluate_with_no_evaluators_is_empty_mapping():
    combined = DatasetEvaluators([])
    assert combined.reset() is None
    assert combined.process([1], [2]) is None
    results = combined.evaluate()
    assert isinstance(results, dict)
    assert len(results) == 0
    assert results == {}


def test_evaluate_skips_evaluators_returning_none_or_empty():
    log = []
    combined = DatasetEvaluators(
        [
            make_recorder("none", log, None),
            DatasetEvaluator(),
            make_recorder("empty", log, {}),
            make_recorder("real", log, {"bbox": {"AP": 1.5}}),
        ]
    )
    results = combined.evaluate()
    assert results == {"bbox": {"AP": 1.5}}
    assert list(results) == ["bbox"]
    # every evaluator was still asked
    assert log == [("none", "evaluate"), ("empty", "evaluate"), ("real", "evaluate")]


def test_evaluate_all_none_gives_empty_mapping():
    combined = DatasetEvaluators([DatasetEvaluator(), DatasetEvaluator()])
    results = combined.evaluate()
    assert results == {}
    assert len(results) == 0


def test_evaluate_rejects_duplicate_result_keys():
    log = []
    combined = DatasetEvaluators(
        [
            make_recorder("a", log, {"segm": {"AP": 2.0}, "bbox": {"AP": 1.0}}),
            make_recorder("b", log, {"bbox": {"AP": 3.0}}),
        ]
    )
    with pytest.raises(AssertionError) as excinfo:
        combined.evaluate()
    assert str(excinfo.value) == "Different evaluators produce results with the same key bbox"


def test_same_key_within_distinct_tasks_is_not_a_conflict():
    log = []
    combined = DatasetEvaluators(
        [
            make_recorder("a", log, {"bbox": {"AP": 1.0}}),
            make_recorder("b", log, {"segm": {"AP": 1.0}}),
        ]
    )
    assert combined.evaluate() == {"bbox": {"AP": 1.0}, "segm": {"AP": 1.0}}


def test_single_evaluator_result_is_passed_through():
    log = []
    combined = DatasetEvaluators([make_recorder("only", log, {"bbox": {"AP": 12.5}})])
    assert combined.evaluate() == {"bbox": {"AP": 12.5}}


def test_nested_dataset_evaluators():
    log = []
    inner = DatasetEvaluators(
        [
            make_recorder("i1", log, {"bbox": {"AP": 1.0}}),
            make_recorder("i2", log, {"segm": {"AP": 2.0}}),
        ]
    )
    outer = DatasetEvaluators([inner, make_recorder("o", log, {"keypoints": {"AP": 3.0}})])
    outer.reset()
    outer.process(["in"], ["out"])
    results = outer.evaluate()
    assert list(results.items()) == [
        ("bbox", {"AP": 1.0}),
        ("segm", {"AP": 2.0}),
        ("keypoints", {"AP": 3.0}),
    ]
    assert log == [
        ("i1", "reset"),
        ("i2", "reset"),
        ("o", "reset"),
        ("i1", "process", ["in"], ["out"]),
        ("i2", "process", ["in"], ["out"]),
        ("o", "process", ["in"], ["out"]),
        ("i1", "evaluate"),
        ("i2", "evaluate"),
        ("o", "evaluate"),
    ]


def test_round_of_reset_process_evaluate_and_a_second_round():
    combined = DatasetEvaluators([make_counter("left"), make_counter("right")])

    combined.reset()
    assert combined.evaluate() == {"left": {"count": 0, "sum": 0}, "right": {"count": 0, "sum": 0}}

    combined.process([1, 2], [10, 20])
    combined.process([3], [30])
    first = combined.evaluate()
    assert first == {"left": {"count": 3, "sum": 60}, "right": {"count": 3, "sum": 60}}
    # evaluating again without new samples gives the same summary
    assert combined.evaluate() == first

    # without a reset the evaluators keep accumulating
    combined.process([4], [40])
    assert combined.evaluate() == {
        "left": {"count": 4, "sum": 100},
        "right": {"count": 4, "sum": 100},
    }

    # a reset starts a new round for every evaluator
    combined.reset()
    assert combined.evaluate() == {"left": {"count": 0, "sum": 0}, "right": {"count": 0, "sum": 0}}
    combined.process([5], [50])
    assert combined.evaluate() == {
        "left": {"count": 1, "sum": 50},
        "right": {"count": 1, "sum": 50},
    }
    assert list(combined.evaluate()) == ["left", "right"]


def test_duplicate_key_failure_does_not_break_later_calls():
    counter = make_counter("bbox")
    clash = make_counter("bbox")
    combined = DatasetEvaluators([counter, clash])
    combined.reset()
    combined.process([1], [5])
    with pytest.raises(AssertionError, match="same key bbox"):
        combined.evaluate()
    # the failure repeats, and the evaluators themselves are still usable
    with pytest.raises(AssertionError, match="same key bbox"):
        combined.evaluate()
    assert DatasetEvaluators([counter]).evaluate() == {"bbox": {"count": 1, "sum": 5}}
