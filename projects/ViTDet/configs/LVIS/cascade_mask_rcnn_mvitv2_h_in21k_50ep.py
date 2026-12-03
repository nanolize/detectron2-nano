from ..common.variants import rescale_schedule, to_mvitv2_huge
from .cascade_mask_rcnn_mvitv2_b_in21k_100ep import dataloader, lr_multiplier, model, train, optimizer

to_mvitv2_huge(model, train)

rescale_schedule(train, lr_multiplier, 1, 2)  # 100ep -> 50ep
lr_multiplier.warmup_length = 250 / train.max_iter

optimizer.lr = 2e-5
