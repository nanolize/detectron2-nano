import datetime
import itertools
import logging
import math
import operator
import os
import tempfile
import time
import warnings
from collections import Counter

import torch
from fvcore.common.checkpoint import Checkpointer
from fvcore.common.checkpoint import PeriodicCheckpointer as _PeriodicCheckpointer
from fvcore.common.param_scheduler import ParamScheduler
from fvcore.common.timer import Timer
from fvcore.nn.precise_bn import get_bn_modules, update_bn_stats

import detectron2.utils.comm as comm
from detectron2.evaluation.testing import flatten_results_dict
from detectron2.solver.lr_scheduler import LRMultiplier
from detectron2.solver.lr_scheduler import LRScheduler as _LRScheduler
from detectron2.utils.events import EventStorage, EventWriter
from detectron2.utils.file_io import PathManager

from .train_loop import HookBase

__all__ = [
    "CallbackHook",
    "IterationTimer",
    "PeriodicWriter",
    "PeriodicCheckpointer",
    "BestCheckpointer",
    "LRScheduler",
    "AutogradProfiler",
    "EvalHook",
    "PreciseBN",
    "TorchProfiler",
    "TorchMemoryStats",
]


def _is_period_end(trainer, period):
    return (trainer.iter + 1) % period == 0 or trainer.iter == trainer.max_iter - 1


def _mb(num_bytes):
    return num_bytes / 1024.0 / 1024.0


class CallbackHook(HookBase):
    def __init__(self, *, before_train=None, after_train=None, before_step=None, after_step=None):
        """Each argument is a function of the trainer."""
        self._before_train = before_train
        self._before_step = before_step
        self._after_step = after_step
        self._after_train = after_train

    def before_train(self):
        if self._before_train:
            self._before_train(self.trainer)

    def after_train(self):
        if self._after_train:
            self._after_train(self.trainer)
        # the callbacks may be closures over the trainer: drop them to break the cycle
        del self._before_train, self._after_train
        del self._before_step, self._after_step

    def before_step(self):
        if self._before_step:
            self._before_step(self.trainer)

    def after_step(self):
        if self._after_step:
            self._after_step(self.trainer)


class IterationTimer(HookBase):
    """Times run_step() (register it first) and logs a summary after training."""

    def __init__(self, warmup_iter=3):
        """The first warmup_iter iterations are left out of the timing."""
        self._warmup_iter = warmup_iter
        self._step_timer = Timer()
        self._start_time = time.perf_counter()
        self._total_timer = Timer()

    def before_train(self):
        self._start_time = time.perf_counter()
        self._total_timer.reset()
        self._total_timer.pause()

    def after_train(self):
        logger = logging.getLogger(__name__)
        total_time = time.perf_counter() - self._start_time
        step_time = self._total_timer.seconds()

        num_iter = self.trainer.storage.iter + 1 - self.trainer.start_iter - self._warmup_iter
        if num_iter > 0 and step_time > 0:
            # some scripts grep this line
            logger.info(
                "Overall training speed: {} iterations in {} ({:.4f} s / it)".format(
                    num_iter, datetime.timedelta(seconds=int(step_time)), step_time / num_iter
                )
            )
        logger.info(
            "Total training time: {} ({} on hooks)".format(
                datetime.timedelta(seconds=int(total_time)),
                datetime.timedelta(seconds=int(total_time - step_time)),
            )
        )

    def before_step(self):
        self._step_timer.reset()
        self._total_timer.resume()

    def after_step(self):
        iter_done = self.trainer.storage.iter - self.trainer.start_iter + 1
        if iter_done >= self._warmup_iter:
            self.trainer.storage.put_scalars(time=self._step_timer.seconds())
        else:
            self._start_time = time.perf_counter()
            self._total_timer.reset()
        self._total_timer.pause()


class PeriodicWriter(HookBase):

    def __init__(self, writers, period=20):
        self._writers = writers
        for w in writers:
            assert isinstance(w, EventWriter), w
        self._period = period

    def after_step(self):
        if _is_period_end(self.trainer, self._period):
            for writer in self._writers:
                writer.write()

    def after_train(self):
        for writer in self._writers:
            # other hooks may have produced data in after_train
            writer.write()
            writer.close()


class PeriodicCheckpointer(_PeriodicCheckpointer, HookBase):

    def before_train(self):
        self.max_iter = self.trainer.max_iter

    def after_step(self):
        self.step(self.trainer.iter)


class BestCheckpointer(HookBase):
    """Register it after the hook that produces the metric (e.g. EvalHook), with its period."""

    def __init__(
        self,
        eval_period: int,
        checkpointer: Checkpointer,
        val_metric: str,
        mode: str = "max",
        file_prefix: str = "model_best",
    ) -> None:
        """val_metric: a storage key such as "bbox/AP50"; mode: "max" or "min"."""
        self._logger = logging.getLogger(__name__)
        self._period = eval_period
        self._val_metric = val_metric
        assert mode in [
            "max",
            "min",
        ], f'Mode "{mode}" to `BestCheckpointer` is unknown. It should be one of {"max", "min"}.'
        self._compare = operator.gt if mode == "max" else operator.lt
        self._checkpointer = checkpointer
        self._file_prefix = file_prefix
        self.best_metric = None
        self.best_iter = None

    def _best_checking(self):
        metric_tuple = self.trainer.storage.latest().get(self._val_metric)
        if metric_tuple is None:
            self._logger.warning(
                f"Given val metric {self._val_metric} does not seem to be computed/stored."
                "Will not be checkpointing based on it."
            )
            return
        latest, metric_iter = metric_tuple
        finite = math.isfinite(latest)

        if self.best_metric is None:
            if not finite:
                return
            message = f"Saved first model at {latest:0.5f} @ {metric_iter} steps"
        elif self._compare(latest, self.best_metric):
            message = (
                f"Saved best model as latest eval score for {self._val_metric} is "
                f"{latest:0.5f}, better than last best score "
                f"{self.best_metric:0.5f} @ iteration {self.best_iter}."
            )
        else:
            self._logger.info(
                f"Not saving as latest eval score for {self._val_metric} is {latest:0.5f}, "
                f"not better than best score {self.best_metric:0.5f} @ iteration {self.best_iter}."
            )
            return
        self._checkpointer.save(f"{self._file_prefix}", iteration=metric_iter)
        self._logger.info(message)
        if finite:
            self.best_metric = latest
            self.best_iter = metric_iter

    def after_step(self):
        # the iterations EvalHook evaluates at
        next_iter = self.trainer.iter + 1
        if (
            self._period > 0
            and next_iter % self._period == 0
            and next_iter != self.trainer.max_iter
        ):
            self._best_checking()

    def after_train(self):
        if self.trainer.iter + 1 >= self.trainer.max_iter:
            self._best_checking()


class LRScheduler(HookBase):

    def __init__(self, optimizer=None, scheduler=None):
        """scheduler: a torch LR scheduler, or a fvcore ParamScheduler of the LR multiplier."""
        self._optimizer = optimizer
        self._scheduler = scheduler

    def before_train(self):
        self._optimizer = self._optimizer or self.trainer.optimizer
        if isinstance(self.scheduler, ParamScheduler):
            self._scheduler = LRMultiplier(
                self._optimizer,
                self.scheduler,
                self.trainer.max_iter,
                last_iter=self.trainer.iter - 1,
            )
        self._best_param_group_id = LRScheduler.get_best_param_group_id(self._optimizer)

    @staticmethod
    def get_best_param_group_id(optimizer):
        """The first group with the most parameters or, if all have one, the most common LR."""
        groups = optimizer.param_groups
        largest = max(len(g["params"]) for g in groups)
        if largest == 1:
            lr = Counter(g["lr"] for g in groups).most_common()[0][0]
            return next(i for i, g in enumerate(groups) if g["lr"] == lr)
        return next(i for i, g in enumerate(groups) if len(g["params"]) == largest)

    def after_step(self):
        lr = self._optimizer.param_groups[self._best_param_group_id]["lr"]
        self.trainer.storage.put_scalar("lr", lr, smoothing_hint=False)
        self.scheduler.step()

    @property
    def scheduler(self):
        return self._scheduler or self.trainer.scheduler

    def state_dict(self):
        if isinstance(self.scheduler, _LRScheduler):
            return self.scheduler.state_dict()
        return {}

    def load_state_dict(self, state_dict):
        if isinstance(self.scheduler, _LRScheduler):
            logging.getLogger(__name__).info("Loading scheduler from state_dict ...")
            self.scheduler.load_state_dict(state_dict)


class TorchProfiler(HookBase):

    def __init__(self, enable_predicate, output_dir, *, activities=None, save_tensorboard=True):
        """save_tensorboard=False writes a chrome trace json per profiled iteration instead."""
        self._enable_predicate = enable_predicate
        self._activities = activities
        self._output_dir = output_dir
        self._save_tensorboard = save_tensorboard

    def before_step(self):
        self._profiler = None
        if not self._enable_predicate(self.trainer):
            return
        on_trace_ready = None
        if self._save_tensorboard:
            on_trace_ready = torch.profiler.tensorboard_trace_handler(
                os.path.join(
                    self._output_dir, "log", "profiler-tensorboard-iter{}".format(self.trainer.iter)
                ),
                f"worker{comm.get_rank()}",
            )
        self._profiler = torch.profiler.profile(
            activities=self._activities,
            on_trace_ready=on_trace_ready,
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True,
        )
        self._profiler.__enter__()

    def after_step(self):
        if self._profiler is None:
            return
        self._profiler.__exit__(None, None, None)
        if self._save_tensorboard:
            return
        PathManager.mkdirs(self._output_dir)
        out_file = os.path.join(
            self._output_dir, "profiler-trace-iter{}.json".format(self.trainer.iter)
        )
        if "://" not in out_file:
            self._profiler.export_chrome_trace(out_file)
            return
        # the profiler can only write local files
        with tempfile.TemporaryDirectory(prefix="detectron2_profiler") as d:
            tmp_file = os.path.join(d, "tmp.json")
            self._profiler.export_chrome_trace(tmp_file)
            with open(tmp_file) as f:
                content = f.read()
        with PathManager.open(out_file, "w") as f:
            f.write(content)


class AutogradProfiler(TorchProfiler):
    """Deprecated: runs torch.autograd.profiler.profile instead."""

    def __init__(self, enable_predicate, output_dir, *, use_cuda=True):
        warnings.warn("AutogradProfiler has been deprecated in favor of TorchProfiler.")
        self._enable_predicate = enable_predicate
        self._use_cuda = use_cuda
        self._output_dir = output_dir

    def before_step(self):
        self._profiler = None
        if self._enable_predicate(self.trainer):
            self._profiler = torch.autograd.profiler.profile(use_cuda=self._use_cuda)
            self._profiler.__enter__()


class EvalHook(HookBase):
    """Enable it on all workers or on none (the others may get a no-op function)."""

    def __init__(self, eval_period, eval_function, eval_after_train=True):
        """eval_period 0: only after training. eval_function returns a nested dict of floats."""
        self._period = eval_period
        self._func = eval_function
        self._eval_after_train = eval_after_train

    def _do_eval(self):
        results = self._func()

        if results:
            assert isinstance(
                results, dict
            ), "Eval function must return a dict. Got {} instead.".format(results)

            flattened = flatten_results_dict(results)
            for k, v in flattened.items():
                try:
                    float(v)
                except Exception as e:
                    raise ValueError(
                        "[EvalHook] eval_function should return a nested dict of float. "
                        "Got '{}: {}' instead.".format(k, v)
                    ) from e
            self.trainer.storage.put_scalars(**flattened, smoothing_hint=False)

        # workers finish evaluating at different times; start the next iteration together
        comm.synchronize()

    def after_step(self):
        next_iter = self.trainer.iter + 1
        # the evaluation of the last iteration happens in after_train
        if (
            self._period > 0
            and next_iter % self._period == 0
            and next_iter != self.trainer.max_iter
        ):
            self._do_eval()

    def after_train(self):
        # not after a failed training
        if self._eval_after_train and self.trainer.iter + 1 >= self.trainer.max_iter:
            self._do_eval()
        # likely a closure over the trainer: drop it to break the cycle
        del self._func


class PreciseBN(HookBase):
    """Replaces the BN moving averages by exact statistics over num_iter batches."""

    def __init__(self, period, model, data_loader, num_iter):
        """period 0 runs it only at the end of training."""
        self._logger = logging.getLogger(__name__)
        self._disabled = len(get_bn_modules(model)) == 0
        if self._disabled:
            self._logger.info(
                "PreciseBN is disabled because model does not contain BN layers in training mode."
            )
            return

        self._model = model
        self._data_loader = data_loader
        self._num_iter = num_iter
        self._period = period
        self._data_iter = None

    def after_step(self):
        next_iter = self.trainer.iter + 1
        if next_iter == self.trainer.max_iter or (
            self._period > 0 and next_iter % self._period == 0
        ):
            self.update_stats()

    def update_stats(self):
        if self._disabled:
            return

        if self._data_iter is None:
            self._data_iter = iter(self._data_loader)

        def data_loader():
            # endless, and continues the same iterator on every call of update_stats
            for num_iter in itertools.count(1):
                if num_iter % 100 == 0:
                    self._logger.info(
                        "Running precise-BN ... {}/{} iterations.".format(num_iter, self._num_iter)
                    )
                yield next(self._data_iter)

        with EventStorage():  # the events of these forward passes are discarded
            self._logger.info(
                "Running precise-BN for {} iterations...  ".format(self._num_iter)
                + "Note that this could produce different statistics every time."
            )
            update_bn_stats(self._model, data_loader(), self._num_iter)


class TorchMemoryStats(HookBase):

    def __init__(self, period=20, max_runs=10):
        self._logger = logging.getLogger(__name__)
        self._period = period
        self._max_runs = max_runs
        self._runs = 0

    def after_step(self):
        if (
            self._runs > self._max_runs
            or not _is_period_end(self.trainer, self._period)
            or not torch.cuda.is_available()
        ):
            return
        self._logger.info(
            " iter: {}  max_reserved_mem: {:.0f}MB  reserved_mem: {:.0f}MB "
            " max_allocated_mem: {:.0f}MB  allocated_mem: {:.0f}MB ".format(
                self.trainer.iter,
                _mb(torch.cuda.max_memory_reserved()),
                _mb(torch.cuda.memory_reserved()),
                _mb(torch.cuda.max_memory_allocated()),
                _mb(torch.cuda.memory_allocated()),
            )
        )
        self._runs += 1
        if self._runs == self._max_runs:
            self._logger.info("\n" + torch.cuda.memory_summary())
        torch.cuda.reset_peak_memory_stats()
