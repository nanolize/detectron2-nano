from fvcore.common.param_scheduler import MultiStepParamScheduler

from detectron2.config.lazy import LazyCall as L
from detectron2.solver.lr_scheduler import WarmupParamScheduler

from ..common.variants import to_mvitv2_huge
from .cascade_mask_rcnn_mvitv2_b_in21k_100ep import dataloader, lr_multiplier, model, train, optimizer

to_mvitv2_huge(model, train)

# 36 epochs
train.max_iter = 67500
lr_multiplier = L(WarmupParamScheduler)(
    scheduler=L(MultiStepParamScheduler)(
        values=[1.0, 0.1, 0.01],
        milestones=[52500, 62500, 67500],
    ),
    warmup_length=250 / train.max_iter,
    warmup_factor=0.001,
)
optimizer.lr = 1.6e-4
