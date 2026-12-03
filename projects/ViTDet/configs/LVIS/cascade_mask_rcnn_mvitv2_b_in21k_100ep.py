from ..COCO.cascade_mask_rcnn_mvitv2_b_in21k_100ep import (
    dataloader,
    model,
    train,
    lr_multiplier,
    optimizer,
)
from ..common.variants import to_lvis

to_lvis(dataloader, model)

# 100 ep = 156250 iters * 64 images/iter / 100000 images/ep
train.max_iter = 156250
train.eval_period = 30000

lr_multiplier.scheduler.milestones = [138889, 150463]
lr_multiplier.scheduler.num_updates = train.max_iter
lr_multiplier.warmup_length = 250 / train.max_iter

optimizer.lr = 1e-4
