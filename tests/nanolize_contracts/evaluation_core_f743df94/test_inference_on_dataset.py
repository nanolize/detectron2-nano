"""inference_on_dataset and inference_context."""

import logging
import pytest
import re
import torch
from torch import nn

from detectron2.evaluation import (
    DatasetEvaluator,
    DatasetEvaluators,
    inference_context,
    inference_on_dataset,
)


def make_recorder(name, log, result):
    class Recorder(DatasetEvaluator):
        def reset(self):
            log.append((name, "reset"))

        def process(self, inputs, outputs):
            log.append((name, "process", inputs, outputs))

        def evaluate(self):
            log.append((name, "evaluate"))
            return result

    return Recorder()


def make_summing_evaluator(task):
    seen = []

    class Summing(DatasetEvaluator):
        def reset(self):
            del seen[:]

        def process(self, inputs, outputs):
            seen.append(outputs)

        def evaluate(self):
            return {task: {"count": len(seen), "sum": sum(seen)}}

    return Summing()


def double(x):
    return x * 2


# ---------------------------------------------------------------- inference_on_dataset


def test_runs_model_on_every_batch_and_returns_evaluator_result():
    log = []
    evaluator = make_recorder("e", log, {"bbox": {"AP": 12.5}})
    results = inference_on_dataset(double, [1, 2, 3], evaluator)
    assert results == {"bbox": {"AP": 12.5}}
    assert log == [
        ("e", "reset"),
        ("e", "process", 1, 2),
        ("e", "process", 2, 4),
        ("e", "process", 3, 6),
        ("e", "evaluate"),
    ]


def test_batches_are_passed_to_model_unchanged_and_in_order():
    calls = []

    def model(inputs):
        calls.append(inputs)
        return [{"n": d["image_id"] + 100} for d in inputs]

    log = []
    loader = [[{"image_id": 1}, {"image_id": 2}], [{"image_id": 3}]]
    inference_on_dataset(model, loader, make_recorder("e", log, {}))
    assert calls == [[{"image_id": 1}, {"image_id": 2}], [{"image_id": 3}]]
    assert log[1:-1] == [
        ("e", "process", [{"image_id": 1}, {"image_id": 2}], [{"n": 101}, {"n": 102}]),
        ("e", "process", [{"image_id": 3}], [{"n": 103}]),
    ]


def test_none_evaluator_still_runs_model_and_returns_empty_mapping():
    calls = []

    def model(x):
        calls.append(x)
        return x

    results = inference_on_dataset(model, [5, 6], None)
    assert calls == [5, 6]
    assert isinstance(results, dict)
    assert results == {}


def test_list_of_evaluators_is_combined():
    log = []
    evaluators = [
        make_recorder("a", log, {"bbox": {"AP": 1.0}}),
        make_recorder("b", log, None),
        make_recorder("c", log, {"segm": {"AP": 2.0}}),
    ]
    results = inference_on_dataset(double, [4], evaluators)
    assert results == {"bbox": {"AP": 1.0}, "segm": {"AP": 2.0}}
    assert list(results.keys()) == ["bbox", "segm"]
    assert log == [
        ("a", "reset"),
        ("b", "reset"),
        ("c", "reset"),
        ("a", "process", 4, 8),
        ("b", "process", 4, 8),
        ("c", "process", 4, 8),
        ("a", "evaluate"),
        ("b", "evaluate"),
        ("c", "evaluate"),
    ]


def test_empty_list_of_evaluators_returns_empty_mapping():
    results = inference_on_dataset(double, [1, 2], [])
    assert results == {}
    assert len(results) == 0


def test_list_of_evaluators_with_duplicate_keys_fails():
    log = []
    evaluators = [
        make_recorder("a", log, {"bbox": {"AP": 1.0}}),
        make_recorder("b", log, {"bbox": {"AP": 2.0}}),
    ]
    with pytest.raises(AssertionError) as excinfo:
        inference_on_dataset(double, [1], evaluators)
    assert str(excinfo.value) == "Different evaluators produce results with the same key bbox"


def test_dataset_evaluators_instance_is_accepted():
    log = []
    combined = DatasetEvaluators(
        [make_recorder("a", log, {"x": 1}), make_recorder("b", log, {"y": 2})]
    )
    assert inference_on_dataset(double, [1], combined) == {"x": 1, "y": 2}


def test_evaluator_returning_none_gives_empty_dict():
    results = inference_on_dataset(double, [1, 2], DatasetEvaluator())
    assert isinstance(results, dict)
    assert results == {}
    log = []
    results = inference_on_dataset(double, [1, 2], make_recorder("e", log, None))
    assert results == {}
    assert log[-1] == ("e", "evaluate")


def test_empty_data_loader_resets_and_evaluates_without_calling_model():
    calls = []

    def model(x):
        calls.append(x)
        return x

    log = []
    results = inference_on_dataset(model, [], make_recorder("e", log, {"bbox": {"AP": 0.0}}))
    assert results == {"bbox": {"AP": 0.0}}
    assert calls == []
    assert log == [("e", "reset"), ("e", "evaluate")]


@pytest.mark.parametrize("num_batches", [1, 2, 5, 6, 7, 11, 13])
def test_every_batch_is_processed_for_any_loader_length(num_batches):
    # the first batches are warm-up for the speed benchmark only; all are evaluated
    evaluator = make_summing_evaluator("task")
    results = inference_on_dataset(double, list(range(num_batches)), evaluator)
    assert results == {"task": {"count": num_batches, "sum": num_batches * (num_batches - 1)}}


def test_same_evaluator_is_reset_between_runs():
    evaluator = make_summing_evaluator("task")
    assert inference_on_dataset(double, [1, 2, 3], evaluator) == {"task": {"count": 3, "sum": 12}}
    # a second run starts from scratch instead of accumulating
    assert inference_on_dataset(double, [10], evaluator) == {"task": {"count": 1, "sum": 20}}
    assert inference_on_dataset(double, [], evaluator) == {"task": {"count": 0, "sum": 0}}


def test_data_loader_without_length_is_rejected():
    calls = []

    def model(x):
        calls.append(x)
        return x

    with pytest.raises(TypeError):
        inference_on_dataset(model, (i for i in range(3)), None)
    assert calls == []


def test_callbacks_are_called_at_each_stage_in_order():
    events = []

    def model(x):
        events.append(("model", x))
        return x + 1

    class Ev(DatasetEvaluator):
        def reset(self):
            events.append("reset")

        def process(self, inputs, outputs):
            events.append(("process", inputs, outputs))

        def evaluate(self):
            events.append("evaluate")
            return {"done": 1}

    callbacks = {
        "on_start": lambda: events.append("on_start"),
        "before_inference": lambda: events.append("before_inference"),
        "after_inference": lambda: events.append("after_inference"),
        "on_end": lambda: events.append("on_end"),
    }
    results = inference_on_dataset(model, [10, 20], Ev(), callbacks=callbacks)
    assert results == {"done": 1}
    assert events == [
        "reset",
        "on_start",
        "before_inference",
        ("model", 10),
        "after_inference",
        ("process", 10, 11),
        "before_inference",
        ("model", 20),
        "after_inference",
        ("process", 20, 21),
        "on_end",
        "evaluate",
    ]


def test_partial_and_empty_callbacks():
    events = []
    results = inference_on_dataset(
        double,
        [1, 2, 3],
        None,
        callbacks={"after_inference": lambda: events.append("after"), "unrelated": None},
    )
    assert results == {}
    assert events == ["after", "after", "after"]

    del events[:]
    inference_on_dataset(
        double,
        [],
        None,
        callbacks={
            "on_start": lambda: events.append("start"),
            "before_inference": lambda: events.append("before"),
            "on_end": lambda: events.append("end"),
        },
    )
    assert events == ["start", "end"]

    assert inference_on_dataset(double, [1], None, callbacks={}) == {}
    assert inference_on_dataset(double, [1], None, callbacks=None) == {}


def test_model_and_evaluator_run_without_gradients():
    grad_states = []
    weight = torch.ones(2, requires_grad=True)

    def model(x):
        grad_states.append(("model", torch.is_grad_enabled()))
        return x * weight

    class Ev(DatasetEvaluator):
        def process(self, inputs, outputs):
            grad_states.append(("process", torch.is_grad_enabled(), outputs.requires_grad))

        def evaluate(self):
            return {"ok": 1}

    with torch.enable_grad():
        results = inference_on_dataset(model, [torch.ones(2), torch.zeros(2)], Ev())
        enabled_after = torch.is_grad_enabled()
    assert results == {"ok": 1}
    assert grad_states == [
        ("model", False),
        ("process", False, False),
        ("model", False),
        ("process", False, False),
    ]
    assert enabled_after is True


@pytest.mark.parametrize("was_training", [True, False])
def test_module_is_in_eval_mode_during_inference_and_restored_after(was_training):
    modes = []

    class Net(nn.Module):
        def forward(self, x):
            modes.append(self.training)
            return x + 1

    model = Net()
    model.train(was_training)
    log = []
    results = inference_on_dataset(model, [1, 2], make_recorder("e", log, {"r": 1}))
    assert results == {"r": 1}
    assert modes == [False, False]
    assert model.training is was_training
    assert log == [
        ("e", "reset"),
        ("e", "process", 1, 2),
        ("e", "process", 2, 3),
        ("e", "evaluate"),
    ]


def test_module_children_follow_eval_mode_and_dropout_is_inactive():
    model = nn.Sequential(nn.Dropout(p=0.5), nn.Identity())
    model.train()
    child_modes = []

    class Ev(DatasetEvaluator):
        def process(self, inputs, outputs):
            child_modes.append([m.training for m in model.modules()])
            # dropout in eval mode is the identity
            assert torch.equal(inputs, outputs)

    inference_on_dataset(model, [torch.ones(64), torch.full((64,), 3.0)], Ev())
    assert child_modes == [[False, False, False], [False, False, False]]
    assert [m.training for m in model.modules()] == [True, True, True]


def test_progress_is_logged(caplog):
    with caplog.at_level(logging.INFO):
        inference_on_dataset(double, [1, 2, 3], None)
    messages = [r.getMessage() for r in caplog.records]
    assert "Start inference on 3 batches" in messages
    start = messages.index("Start inference on 3 batches")
    totals = [m for m in messages[start + 1 :] if m.startswith("Total inference")]
    assert len(totals) == 2
    # the numbers are measured; only their form is fixed
    assert re.fullmatch(
        r"Total inference time: \d+:\d\d:\d\d(\.\d{6})? "
        r"\(\d+\.\d{6} s / iter per device, on 1 devices\)",
        totals[0],
    )
    assert re.fullmatch(
        r"Total inference pure compute time: \d+:\d\d:\d\d "
        r"\(\d+\.\d{6} s / iter per device, on 1 devices\)",
        totals[1],
    )
    by_message = {r.getMessage(): r.levelno for r in caplog.records}
    assert by_message["Start inference on 3 batches"] == logging.INFO
    assert by_message[totals[0]] == logging.INFO


def test_empty_loader_logs_zero_batches(caplog):
    with caplog.at_level(logging.INFO):
        inference_on_dataset(double, [], None)
    messages = [r.getMessage() for r in caplog.records]
    assert "Start inference on 0 batches" in messages
    assert len([m for m in messages if m.startswith("Total inference time: ")]) == 1


# ---------------------------------------------------------------- inference_context


def test_inference_context_switches_training_model_to_eval_and_back():
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    model.train()
    assert all(m.training for m in model.modules())
    with inference_context(model):
        assert model.training is False
        assert [m.training for m in model.modules()] == [False, False, False]
    assert model.training is True
    assert [m.training for m in model.modules()] == [True, True, True]


def test_inference_context_keeps_eval_model_in_eval():
    model = nn.Sequential(nn.Linear(2, 2))
    model.eval()
    with inference_context(model):
        assert model.training is False
    assert model.training is False
    assert [m.training for m in model.modules()] == [False, False]


def test_inference_context_makes_batchnorm_use_running_statistics():
    torch.manual_seed(0)
    bn = nn.BatchNorm1d(1)
    bn.train()
    x = torch.tensor([[1.0], [3.0]])
    with inference_context(bn):
        inside = bn(x)
    # eval mode: fresh running stats (mean 0, var 1) are used and left untouched
    assert torch.allclose(inside, x / (1.0 + 1e-5) ** 0.5, atol=1e-6)
    assert float(bn.running_mean) == 0.0
    assert int(bn.num_batches_tracked) == 0
    # back in training mode, a forward pass updates the running statistics
    bn(x)
    assert int(bn.num_batches_tracked) == 1
    assert float(bn.running_mean) == pytest.approx(0.2)


def test_inference_context_can_be_nested_and_reused():
    model = nn.Linear(1, 1)
    model.train()
    with inference_context(model):
        assert model.training is False
        with inference_context(model):
            assert model.training is False
        # the inner context restores the mode it found: eval
        assert model.training is False
    assert model.training is True

    with inference_context(model):
        assert model.training is False
    assert model.training is True

    model.eval()
    with inference_context(model):
        assert model.training is False
    assert model.training is False
    model.train()
    assert model.training is True
