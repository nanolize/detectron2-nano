from ..common.variants import rescale_schedule, to_mvitv2_large
from .cascade_mask_rcnn_mvitv2_b_in21k_100ep import dataloader, lr_multiplier, model, train, optimizer

to_mvitv2_large(model, train)

rescale_schedule(train, lr_multiplier, 1, 2)  # 100ep -> 50ep
lr_multiplier.warmup_length = 250 / train.max_iter

optimizer.lr = 4e-5
