from ..COCO.cascade_mask_rcnn_swin_b_in21k_50ep import (
    dataloader,
    model,
    train,
    lr_multiplier,
    optimizer,
)
from ..common.variants import to_lvis

to_lvis(dataloader, model)

model.backbone.bottom_up.drop_path_rate = 0.3

# 100 ep = 156250 iters * 64 images/iter / 100000 images/ep,
# halved: the model performs better with 50 epochs
train.max_iter = 156250 // 2
train.eval_period = 30000

lr_multiplier.scheduler.milestones = [milestone // 2 for milestone in [138889, 150463]]
lr_multiplier.scheduler.num_updates = train.max_iter
lr_multiplier.warmup_length = 250 / train.max_iter

optimizer.lr = 1e-4
