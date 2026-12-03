from .mask_rcnn_R_50_FPN_100ep_LSJ import dataloader, lr_multiplier, model, optimizer, train
from detectron2.config.lazy import LazyCall as L
from detectron2.modeling.backbone.regnet import RegNet, SimpleStem, ResBottleneckBlock

# The backbone of COCO-InstanceSegmentation/mask_rcnn_regnety_4gf_dds_fpn_1x.py
model.backbone.bottom_up = L(RegNet)(
    stem_class=SimpleStem,
    stem_width=32,
    block_class=ResBottleneckBlock,
    depth=22,
    w_a=31.41,
    w_0=96,
    w_m=2.24,
    group_width=64,
    se_ratio=0.25,
    norm="SyncBN",
    out_features=["s1", "s2", "s3", "s4"],
)
model.pixel_std = [57.375, 57.120, 58.395]

# RegNets are faster with the cudnn benchmark mode.
train.cudnn_benchmark = True
