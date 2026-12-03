from ..common.variants import rescale_schedule, to_vit_huge
from .cascade_mask_rcnn_vitdet_b_100ep import dataloader, lr_multiplier, model, train, optimizer

to_vit_huge(model, train, optimizer, drop_path_rate=0.5)
rescale_schedule(train, lr_multiplier, 3, 4)  # 100ep -> 75ep
