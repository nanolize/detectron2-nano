"""Edges of the evaluation loop and of result checking, recorded on the original."""

import logging
import numpy as np
from collections import OrderedDict
from torch import nn

from detectron2.config import CfgNode
from detectron2.evaluation import (
    DatasetEvaluator,
    DatasetEvaluators,
    inference_context,
    inference_on_dataset,
    print_csv_format,
    verify_results,
)


def collect_logs(call):
    """Run ``call`` and return [what it returned or exited with, the log lines it emitted]."""
    lines = []

    class Collect(logging.Handler):
        def emit(self, record):
            lines.append("%s:%s" % (record.levelname, record.getMessage()))

    root = logging.getLogger()
    handler = Collect(level=logging.INFO)
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        try:
            outcome = call()
        except SystemExit as e:
            outcome = "SystemExit(%r)" % (e.code,)
    finally:
        root.setLevel(old_level)
        root.removeHandler(handler)
    return [outcome, lines]


def make_recorder(name, log, result):
    class Recorder(DatasetEvaluator):
        def reset(self):
            log.append("%s.reset" % name)

        def process(self, inputs, outputs):
            log.append("%s.process(%r, %r)" % (name, inputs, outputs))

        def evaluate(self):
            log.append("%s.evaluate" % name)
            return result

    return Recorder()


def expecting(expected_results):
    return CfgNode({"TEST": {"EXPECTED_RESULTS": expected_results}})


# ---------------------------------------------------------------- DatasetEvaluators


def scenario_evaluators_merge_three_results_with_none_between():
    log = []
    combined = DatasetEvaluators(
        [
            make_recorder("a", log, {"segm": {"AP": 1.5}, "bbox": {"AP": 2.5}}),
            make_recorder("b", log, None),
            make_recorder("c", log, {"sem_seg": {"mIoU": 3.5}}),
        ]
    )
    combined.reset()
    combined.process([1], [2])
    results = combined.evaluate()
    return [list(results.items()), log]


def scenario_evaluators_given_as_tuple():
    log = []
    combined = DatasetEvaluators(
        (make_recorder("a", log, {"x": 1}), make_recorder("b", log, {"y": 2}))
    )
    combined.reset()
    combined.process("in", "out")
    return [list(combined.evaluate().items()), log]


def scenario_evaluators_duplicate_key_in_third_evaluator():
    log = []
    combined = DatasetEvaluators(
        [
            make_recorder("a", log, {"bbox": {"AP": 1.0}}),
            make_recorder("b", log, {"segm": {"AP": 2.0}}),
            make_recorder("c", log, {"keypoints": {"AP": 3.0}, "segm": {"AP": 4.0}}),
        ]
    )
    return combined.evaluate()


def scenario_evaluators_duplicate_integer_key():
    log = []
    combined = DatasetEvaluators(
        [make_recorder("a", log, {7: "x"}), make_recorder("b", log, {7: "y"})]
    )
    return combined.evaluate()


def scenario_evaluators_evaluate_twice_then_reset_and_evaluate():
    log = []
    combined = DatasetEvaluators([make_recorder("a", log, {"x": 1})])
    first = dict(combined.evaluate())
    second = dict(combined.evaluate())
    combined.reset()
    third = dict(combined.evaluate())
    return [first, second, third, log]


def scenario_evaluators_empty_list_full_round():
    combined = DatasetEvaluators([])
    return [combined.reset(), combined.process([1], [2]), dict(combined.evaluate())]


def scenario_base_evaluator_full_round():
    evaluator = DatasetEvaluator()
    return [evaluator.reset(), evaluator.process([1], [2]), evaluator.evaluate()]


# ---------------------------------------------------------------- inference_on_dataset


def scenario_inference_thirteen_batches_two_evaluators():
    log = []
    results = inference_on_dataset(
        lambda x: x * x,
        list(range(13)),
        [
            make_recorder("a", log, {"bbox": {"AP": 1.0}}),
            make_recorder("b", log, {"segm": {"AP": 2.0}}),
        ],
    )
    return [list(results.items()), log]


def scenario_inference_events_and_module_mode_after_model_raises_on_second_batch():
    log = []
    modes = []

    class Net(nn.Module):
        def forward(self, x):
            modes.append(self.training)
            if x == 2:
                raise ValueError("bad batch %d" % x)
            return x + 1

    model = Net()
    model.train()
    callbacks = {
        "on_start": lambda: log.append("on_start"),
        "before_inference": lambda: log.append("before_inference"),
        "after_inference": lambda: log.append("after_inference"),
        "on_end": lambda: log.append("on_end"),
    }
    try:
        inference_on_dataset(
            model, [1, 2, 3], make_recorder("e", log, {"x": 1}), callbacks=callbacks
        )
    except ValueError as e:
        log.append("raised ValueError: %s" % e)
    return [log, modes, model.training]


def scenario_inference_events_and_module_mode_after_process_raises_on_first_batch():
    log = []

    class Failing(DatasetEvaluator):
        def reset(self):
            log.append("reset")

        def process(self, inputs, outputs):
            log.append("process %r" % (inputs,))
            raise RuntimeError("cannot process %r" % (outputs,))

        def evaluate(self):
            log.append("evaluate")
            return {"x": 1}

    model = nn.Identity()
    model.train()
    try:
        inference_on_dataset(model, [1, 2], Failing())
    except RuntimeError as e:
        log.append("raised RuntimeError: %s" % e)
    return [log, model.training]


def scenario_inference_events_and_module_mode_after_evaluate_raises():
    log = []

    class Failing(DatasetEvaluator):
        def process(self, inputs, outputs):
            log.append("process %r %r" % (inputs, outputs))

        def evaluate(self):
            raise KeyError("no predictions")

    model = nn.Identity()
    model.train()
    try:
        inference_on_dataset(
            model, [1, 2], Failing(), callbacks={"on_end": lambda: log.append("on_end")}
        )
    except KeyError as e:
        log.append("raised KeyError: %s" % e)
    return [log, model.training]


def scenario_inference_single_batch_string_inputs():
    log = []
    results = inference_on_dataset(
        lambda s: s.upper(), ["abc"], make_recorder("e", log, {"t": {"m": 1}})
    )
    return [dict(results), log]


def scenario_inference_loader_is_a_dict_of_batches():
    log = []
    results = inference_on_dataset(
        lambda k: k + "!", OrderedDict([("a", 1), ("b", 2)]), make_recorder("e", log, {"n": 2})
    )
    return [dict(results), log]


def scenario_inference_evaluator_returns_empty_dict():
    log = []
    results = inference_on_dataset(lambda x: x, [1], make_recorder("e", log, {}))
    return [results, log]


def scenario_inference_evaluator_returns_non_dict_value():
    log = []
    results = inference_on_dataset(lambda x: x, [1], make_recorder("e", log, [("AP", 1.5)]))
    return [results, log]


def scenario_inference_evaluator_list_all_returning_none():
    log = []
    results = inference_on_dataset(
        lambda x: x, [1], [make_recorder("a", log, None), make_recorder("b", log, None)]
    )
    return [dict(results), log]


def scenario_inference_callback_values_called_only_for_known_keys():
    log = []
    results = inference_on_dataset(
        lambda x: x,
        [1, 2],
        None,
        callbacks={
            "on_end": lambda: log.append("on_end"),
            "on_batch": lambda: log.append("on_batch"),
            "before_inference": lambda: log.append("before_inference"),
        },
    )
    return [dict(results), log]


# ---------------------------------------------------------------- inference_context


def scenario_inference_context_modes_after_body_raises_in_training_model():
    model = nn.Sequential(nn.Linear(1, 1))
    model.train()
    inside = []
    try:
        with inference_context(model):
            inside.append([m.training for m in model.modules()])
            raise ValueError("boom")
    except ValueError as e:
        inside.append("raised ValueError: %s" % e)
    return [inside, [m.training for m in model.modules()]]


def scenario_inference_context_modes_for_eval_child_of_training_parent():
    model = nn.Sequential(nn.Linear(1, 1), nn.Dropout())
    model.train()
    model[1].eval()
    before = [m.training for m in model.modules()]
    with inference_context(model):
        inside = [m.training for m in model.modules()]
    return [before, inside, [m.training for m in model.modules()]]


def scenario_inference_context_modes_for_training_child_of_eval_parent():
    model = nn.Sequential(nn.Linear(1, 1), nn.Dropout())
    model.eval()
    model[1].train()
    before = [m.training for m in model.modules()]
    with inference_context(model):
        inside = [m.training for m in model.modules()]
    return [before, inside, [m.training for m in model.modules()]]


def scenario_inference_context_mode_after_body_switched_eval_model_to_train():
    model = nn.Linear(1, 1)
    model.eval()
    with inference_context(model):
        model.train()
        inside = model.training
    return [inside, model.training]


def scenario_inference_context_yielded_value():
    model = nn.Linear(1, 1)
    with inference_context(model) as value:
        pass
    return value


# ---------------------------------------------------------------- print_csv_format


def scenario_print_csv_numpy_scalars_and_bools():
    results = OrderedDict(
        [
            (
                "bbox",
                OrderedDict(
                    [
                        ("AP", np.float32(0.5)),
                        ("AP50", np.float64(12.34565)),
                        ("n", np.int64(3)),
                        ("ok", True),
                    ]
                ),
            )
        ]
    )
    return collect_logs(lambda: print_csv_format(results))


def scenario_print_csv_huge_tiny_negative_zero_and_infinite_values():
    results = OrderedDict(
        [
            (
                "t",
                OrderedDict(
                    [
                        ("a", 1e10),
                        ("b", 1e-10),
                        ("c", -0.0),
                        ("d", float("inf")),
                        ("e", float("-inf")),
                        ("f", -1e-10),
                    ]
                ),
            )
        ]
    )
    return collect_logs(lambda: print_csv_format(results))


def scenario_print_csv_scalar_none_list_and_string_task_values():
    results = OrderedDict(
        [("a", None), ("b", [1, 2]), ("c", "text"), ("d", 0.1 + 0.2), ("e", ("AP", 1)), (5, 6)]
    )
    return collect_logs(lambda: print_csv_format(results))


def scenario_print_csv_metric_names_with_dash_at_edges():
    results = OrderedDict(
        [
            (
                "bbox",
                OrderedDict(
                    [("-AP", 1), ("AP-", 2), ("A-P", 3), ("AP_x", 4), ("AP x", 5), ("", 6)]
                ),
            )
        ]
    )
    return collect_logs(lambda: print_csv_format(results))


def scenario_print_csv_task_name_with_dash_and_integer_task():
    results = OrderedDict([("bbox-val", {"AP": 1}), (3, {"AP": 2})])
    return collect_logs(lambda: print_csv_format(results))


def scenario_print_csv_three_metrics_with_integer_value():
    results = {"panoptic_seg": OrderedDict([("PQ", 40.0625), ("SQ", 77.5), ("RQ", 50)])}
    return collect_logs(lambda: print_csv_format(results))


def scenario_print_csv_non_empty_list_of_pairs():
    return print_csv_format([("bbox", {"AP": 1.0})])


def scenario_print_csv_non_empty_tuple():
    return print_csv_format((1, 2))


# ---------------------------------------------------------------- verify_results


def scenario_verify_two_expectations_second_out_of_tolerance():
    cfg = expecting([["bbox", "AP", 38.5, 0.5], ["segm", "AP", 35.0, 0.25]])
    results = OrderedDict([("bbox", {"AP": 38.5}), ("segm", {"AP": 35.5})])
    return collect_logs(lambda: verify_results(cfg, results))


def scenario_verify_nan_metric():
    cfg = expecting([["bbox", "AP", 38.5, 0.5]])
    return collect_logs(lambda: verify_results(cfg, {"bbox": {"AP": float("nan")}}))


def scenario_verify_metric_missing_from_task():
    cfg = expecting([["bbox", "AP75", 38.5, 0.5]])
    return collect_logs(lambda: verify_results(cfg, {"bbox": {"AP": 38.5, "AP50": 60.0}}))


def scenario_verify_task_missing_from_results():
    cfg = expecting([["bbox", "AP", 38.5, 0.5], ["segm", "AP", 35.0, 0.25]])
    return verify_results(cfg, {"bbox": {"AP": 38.5}})


def scenario_verify_many_results_fail_with_wrapped_actual_results():
    cfg = expecting(
        [["bbox", "AP", 38.5, 0.5], ["segm", "AP", 35.0, 0.25], ["bbox", "APl", 50.0, 1.0]]
    )
    results = {
        "segm": {"AP": 10.0, "AP50": 20.0, "AP75": 30.0, "APs": 40.0, "APm": 50.0, "APl": 60.0},
        "bbox": {"APl": 51.0, "APm": 41.0, "APs": 21.0, "AP75": 41.5, "AP50": 59.5, "AP": 38.25},
    }
    return collect_logs(lambda: verify_results(cfg, results))


def scenario_verify_numpy_metric_within_tolerance():
    cfg = expecting([["bbox", "AP", 38.5, 0.5]])
    return collect_logs(lambda: verify_results(cfg, {"bbox": {"AP": np.float64(38.75)}}))


def scenario_verify_integer_metric_and_integer_expectation():
    cfg = expecting([["bbox", "AP", 38, 1]])
    return collect_logs(lambda: verify_results(cfg, {"bbox": {"AP": 39}}))


def scenario_verify_negative_tolerance():
    cfg = expecting([["bbox", "AP", 38.5, -1.0]])
    return collect_logs(lambda: verify_results(cfg, {"bbox": {"AP": 38.5}}))


def scenario_verify_passes_then_fails_then_passes():
    cfg = expecting([["bbox", "AP", 38.5, 0.5]])
    return [
        collect_logs(lambda: verify_results(cfg, {"bbox": {"AP": 38.5}})),
        collect_logs(lambda: verify_results(cfg, {"bbox": {"AP": 48.5}})),
        collect_logs(lambda: verify_results(cfg, {"bbox": {"AP": 38.0}})),
    ]


def scenario_verify_no_expectations_and_empty_results():
    cfg = expecting([])
    return collect_logs(lambda: verify_results(cfg, {}))
