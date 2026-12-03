# Copyright (c) Facebook, Inc. and its affiliates.


def add_deeplab_config(cfg):
    # Random crops are retried until no single category covers more than this share of the crop.
    cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA = 1.0
    cfg.SOLVER.POLY_LR_POWER = 0.9
    cfg.SOLVER.POLY_LR_CONSTANT_ENDING = 0.0
    head = cfg.MODEL.SEM_SEG_HEAD
    head.LOSS_TYPE = "hard_pixel_mining"  # or "cross_entropy"
    head.PROJECT_FEATURES = ["res2"]
    head.PROJECT_CHANNELS = [48]
    head.ASPP_CHANNELS = 256
    head.ASPP_DILATIONS = [6, 12, 18]
    head.ASPP_DROPOUT = 0.1
    head.USE_DEPTHWISE_SEPARABLE_CONV = False
    resnets = cfg.MODEL.RESNETS
    resnets.RES4_DILATION = 1
    resnets.RES5_MULTI_GRID = [1, 2, 4]
    resnets.STEM_TYPE = "deeplab"  # or "basic"
