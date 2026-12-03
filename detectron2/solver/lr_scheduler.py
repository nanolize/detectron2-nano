import logging
import math
from bisect import bisect_right
from typing import List

import torch
from fvcore.common.param_scheduler import (
    CompositeParamScheduler,
    ConstantParamScheduler,
    LinearParamScheduler,
    ParamScheduler,
)

try:
    from torch.optim.lr_scheduler import LRScheduler
except ImportError:
    from torch.optim.lr_scheduler import _LRScheduler as LRScheduler

logger = logging.getLogger(__name__)


class WarmupParamScheduler(CompositeParamScheduler):
    def __init__(
        self,
        scheduler: ParamScheduler,
        warmup_factor: float,
        warmup_length: float,
        warmup_method: str = "linear",
        rescale_interval: bool = False,
    ):
        """warmup_length: share of the training, in [0, 1]; warmup_factor: of the initial value."""
        end = scheduler(0.0 if rescale_interval else warmup_length)
        start = warmup_factor * scheduler(0.0)
        if warmup_method == "constant":
            warmup = ConstantParamScheduler(start)
        elif warmup_method == "linear":
            warmup = LinearParamScheduler(start, end)
        else:
            raise ValueError("Unknown warmup method: {}".format(warmup_method))
        super().__init__(
            [warmup, scheduler],
            interval_scaling=["rescaled", "rescaled" if rescale_interval else "fixed"],
            lengths=[warmup_length, 1 - warmup_length],
        )


class LRMultiplier(LRScheduler):
    """Sets every LR of the optimizer to its initial value times multiplier(iter / max_iter)."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        multiplier: ParamScheduler,
        max_iter: int,
        last_iter: int = -1,
    ):
        if not isinstance(multiplier, ParamScheduler):
            raise ValueError(
                "_LRMultiplier(multiplier=) must be an instance of fvcore "
                f"ParamScheduler. Got {multiplier} instead."
            )
        self._multiplier = multiplier
        self._max_iter = max_iter
        super().__init__(optimizer, last_epoch=last_iter)

    def state_dict(self):
        return {"base_lrs": self.base_lrs, "last_epoch": self.last_epoch}

    def get_lr(self) -> List[float]:
        multiplier = self._multiplier(self.last_epoch / self._max_iter)
        return [base_lr * multiplier for base_lr in self.base_lrs]


def _warn_deprecated(name):
    logger.warning(f"{name} is deprecated! Use LRMultipilier with fvcore ParamScheduler instead!")


def _init_warmup(self, optimizer, warmup_factor, warmup_iters, warmup_method, last_epoch):
    self.warmup_factor = warmup_factor
    self.warmup_iters = warmup_iters
    self.warmup_method = warmup_method
    # "epoch" in the torch interface means iteration here
    LRScheduler.__init__(self, optimizer, last_epoch)


def _warmup(self):
    return _get_warmup_factor_at_iter(
        self.warmup_method, self.last_epoch, self.warmup_iters, self.warmup_factor
    )


class WarmupMultiStepLR(LRScheduler):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        milestones: List[int],
        gamma: float = 0.1,
        warmup_factor: float = 0.001,
        warmup_iters: int = 1000,
        warmup_method: str = "linear",
        last_epoch: int = -1,
    ):
        _warn_deprecated("WarmupMultiStepLR")
        if list(milestones) != sorted(milestones):
            raise ValueError(
                "Milestones should be a list of increasing integers. Got {}", milestones
            )
        self.milestones = milestones
        self.gamma = gamma
        _init_warmup(self, optimizer, warmup_factor, warmup_iters, warmup_method, last_epoch)

    def get_lr(self) -> List[float]:
        warmup = _warmup(self)
        decay = self.gamma ** bisect_right(self.milestones, self.last_epoch)
        return [base_lr * warmup * decay for base_lr in self.base_lrs]

    def _compute_values(self) -> List[float]:
        return self.get_lr()


class WarmupCosineLR(LRScheduler):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_iters: int,
        warmup_factor: float = 0.001,
        warmup_iters: int = 1000,
        warmup_method: str = "linear",
        last_epoch: int = -1,
    ):
        _warn_deprecated("WarmupCosineLR")
        self.max_iters = max_iters
        _init_warmup(self, optimizer, warmup_factor, warmup_iters, warmup_method, last_epoch)

    def get_lr(self) -> List[float]:
        warmup = _warmup(self)
        cosine = 1.0 + math.cos(math.pi * self.last_epoch / self.max_iters)
        return [base_lr * warmup * 0.5 * cosine for base_lr in self.base_lrs]

    def _compute_values(self) -> List[float]:
        return self.get_lr()


def _get_warmup_factor_at_iter(
    method: str, iter: int, warmup_iters: int, warmup_factor: float
) -> float:
    if iter >= warmup_iters:
        return 1.0
    if method == "constant":
        return warmup_factor
    if method == "linear":
        alpha = iter / warmup_iters
        return warmup_factor * (1 - alpha) + alpha
    raise ValueError("Unknown warmup method: {}".format(method))
