from ..common.variants import lvis_box_predictor_args, to_cascade_rcnn
from .mask_rcnn_vitdet_b_100ep import dataloader, lr_multiplier, model, optimizer, train

to_cascade_rcnn(model.roi_heads, **lvis_box_predictor_args(dataloader))
