from ..common.variants import to_vit_huge
from .mask_rcnn_vitdet_b_100ep import dataloader, lr_multiplier, model, train, optimizer

to_vit_huge(model, train, optimizer, drop_path_rate=0.4)
optimizer.lr = 1e-4
