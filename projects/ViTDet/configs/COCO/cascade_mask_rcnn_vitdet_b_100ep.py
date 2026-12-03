from ..common.variants import to_cascade_rcnn
from .mask_rcnn_vitdet_b_100ep import dataloader, lr_multiplier, model, train, optimizer

to_cascade_rcnn(model.roi_heads)
