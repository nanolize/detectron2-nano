from fvcore.common.param_scheduler import MultiStepParamScheduler

from detectron2.config.lazy import LazyCall as L
from detectron2.solver import WarmupParamScheduler


def default_X_scheduler(num_X):
    """
    The multi-step LR multiplier of a "1x", "3x", ... schedule: every 1x is 90000 iterations
    at batch size 16 (~12 COCO epochs), and the LR is decayed twice at the end of training.
    """
    total_steps_16bs = num_X * 90000
    if num_X <= 2:
        # The scheduler is scale-invariant: these act as [6, 8, 9] ninths of the training.
        milestones = [60000, 80000, 90000]
    else:
        milestones = [total_steps_16bs - 60000, total_steps_16bs - 20000, total_steps_16bs]
    return L(WarmupParamScheduler)(
        scheduler=L(MultiStepParamScheduler)(values=[1.0, 0.1, 0.01], milestones=milestones),
        warmup_length=1000 / total_steps_16bs,
        warmup_method="linear",
        warmup_factor=0.001,
    )


lr_multiplier_1x = default_X_scheduler(1)
lr_multiplier_2x = default_X_scheduler(2)
lr_multiplier_3x = default_X_scheduler(3)
lr_multiplier_6x = default_X_scheduler(6)
lr_multiplier_9x = default_X_scheduler(9)
