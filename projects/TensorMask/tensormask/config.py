# -*- coding: utf-8 -*-
# Copyright (c) Facebook, Inc. and its affiliates.
from detectron2.config.config import CfgNode as CN


def add_tensormask_config(cfg):
    cfg.MODEL.TENSOR_MASK = CN()
    tm = cfg.MODEL.TENSOR_MASK

    tm.IN_FEATURES = ["p2", "p3", "p4", "p5", "p6", "p7"]
    tm.NUM_CONVS = 4
    tm.NUM_CLASSES = 80
    tm.CLS_CHANNELS = 256
    tm.BBOX_CHANNELS = 128
    tm.MASK_CHANNELS = 128

    tm.SCORE_THRESH_TEST = 0.05
    # candidates kept over all levels before NMS
    tm.TOPK_CANDIDATES_TEST = 6000
    tm.NMS_THRESH_TEST = 0.5

    # weights on (dx, dy, dw, dh)
    tm.BBOX_REG_WEIGHTS = (1.5, 1.5, 0.75, 0.75)

    tm.FOCAL_LOSS_GAMMA = 3.0
    tm.FOCAL_LOSS_ALPHA = 0.3

    tm.MASK_LOSS_WEIGHT = 2.0
    # weight of the positive pixels of a mask
    tm.POSITIVE_WEIGHT = 1.5
    tm.ALIGNED_ON = False
    tm.BIPYRAMID_ON = False
