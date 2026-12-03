import datetime
import logging
import time
from collections import OrderedDict, abc
from contextlib import ExitStack, contextmanager
from typing import List, Union

import torch
from torch import nn

from detectron2.utils.comm import get_world_size, is_main_process
from detectron2.utils.logger import log_every_n_seconds


class DatasetEvaluator:
    """Accumulates model inputs/outputs with process() and summarizes them in evaluate()."""

    def reset(self):
        pass

    def process(self, inputs, outputs):
        """inputs: the batch the model was called with; outputs: what it returned."""
        pass

    def evaluate(self):
        """Returns {task name: {metric name: score}} by convention, or None."""
        pass


class DatasetEvaluators(DatasetEvaluator):
    def __init__(self, evaluators):
        super().__init__()
        self._evaluators = evaluators

    def reset(self):
        for evaluator in self._evaluators:
            evaluator.reset()

    def process(self, inputs, outputs):
        for evaluator in self._evaluators:
            evaluator.process(inputs, outputs)

    def evaluate(self):
        results = OrderedDict()
        for evaluator in self._evaluators:
            result = evaluator.evaluate()
            if is_main_process() and result is not None:
                for k, v in result.items():
                    assert (
                        k not in results
                    ), "Different evaluators produce results with the same key {}".format(k)
                    results[k] = v
        return results


def inference_on_dataset(
    model,
    data_loader,
    evaluator: Union[DatasetEvaluator, List[DatasetEvaluator], None],
    callbacks=None,
):
    """callbacks: {"on_start" | "before_inference" | "after_inference" | "on_end": function()}"""
    num_devices = get_world_size()
    logger = logging.getLogger(__name__)
    total = len(data_loader)
    logger.info("Start inference on {} batches".format(total))

    if evaluator is None:
        evaluator = DatasetEvaluators([])
    if isinstance(evaluator, abc.MutableSequence):
        evaluator = DatasetEvaluators(evaluator)
    evaluator.reset()

    def callback(name):
        dict.get(callbacks or {}, name, lambda: None)()

    num_warmup = min(5, total - 1)
    start_time = time.perf_counter()
    data_time = compute_time = eval_time = 0
    with ExitStack() as stack:
        if isinstance(model, nn.Module):
            stack.enter_context(inference_context(model))
        stack.enter_context(torch.no_grad())

        tick = time.perf_counter()
        callback("on_start")
        for idx, inputs in enumerate(data_loader):
            data_time += time.perf_counter() - tick
            if idx == num_warmup:
                # timings start over once the warmup batches are done
                start_time = time.perf_counter()
                data_time = compute_time = eval_time = 0

            tick = time.perf_counter()
            callback("before_inference")
            outputs = model(inputs)
            callback("after_inference")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            compute_time += time.perf_counter() - tick

            tick = time.perf_counter()
            evaluator.process(inputs, outputs)
            eval_time += time.perf_counter() - tick

            iters = idx + 1 - num_warmup * int(idx >= num_warmup)
            total_per_iter = (time.perf_counter() - start_time) / iters
            if idx >= num_warmup * 2 or compute_time / iters > 5:
                eta = datetime.timedelta(seconds=int(total_per_iter * (total - idx - 1)))
                log_every_n_seconds(
                    logging.INFO,
                    (
                        f"Inference done {idx + 1}/{total}. "
                        f"Dataloading: {data_time / iters:.4f} s/iter. "
                        f"Inference: {compute_time / iters:.4f} s/iter. "
                        f"Eval: {eval_time / iters:.4f} s/iter. "
                        f"Total: {total_per_iter:.4f} s/iter. "
                        f"ETA={eta}"
                    ),
                    n=5,
                )
            tick = time.perf_counter()
        callback("on_end")

    total_time = time.perf_counter() - start_time
    # these two lines are parsed by grep (dev/parse_results.sh)
    logger.info(
        "Total inference time: {} ({:.6f} s / iter per device, on {} devices)".format(
            datetime.timedelta(seconds=total_time), total_time / (total - num_warmup), num_devices
        )
    )
    logger.info(
        "Total inference pure compute time: {} ({:.6f} s / iter per device, on {} devices)".format(
            datetime.timedelta(seconds=int(compute_time)),
            compute_time / (total - num_warmup),
            num_devices,
        )
    )

    results = evaluator.evaluate()
    return {} if results is None else results


@contextmanager
def inference_context(model):
    """Puts the module in eval mode for the context and restores its mode afterwards."""
    training_mode = model.training
    model.eval()
    yield
    model.train(training_mode)
