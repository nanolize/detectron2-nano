from ..common.variants import to_vit_large
from .cascade_mask_rcnn_vitdet_b_100ep import dataloader, lr_multiplier, model, train, optimizer

to_vit_large(model, train, optimizer)
