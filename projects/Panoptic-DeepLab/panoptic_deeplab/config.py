# Copyright (c) Facebook, Inc. and its affiliates.
from detectron2.config import CfgNode as CN
from detectron2.projects.deeplab import add_deeplab_config


def add_panoptic_deeplab_config(cfg):
    add_deeplab_config(cfg)
    cfg.INPUT.GAUSSIAN_SIGMA = 10
    cfg.INPUT.IGNORE_STUFF_IN_OFFSET = True
    cfg.INPUT.SMALL_INSTANCE_AREA = 4096
    cfg.INPUT.SMALL_INSTANCE_WEIGHT = 3
    cfg.INPUT.IGNORE_CROWD_IN_SEMANTIC = False
    cfg.SOLVER.OPTIMIZER = "ADAM"
    # HEAD_CHANNELS: width of the extra convolution before the predictor.
    cfg.MODEL.SEM_SEG_HEAD.HEAD_CHANNELS = 256
    cfg.MODEL.SEM_SEG_HEAD.LOSS_TOP_K = 0.2
    cfg.MODEL.INS_EMBED_HEAD = head = CN()
    head.NAME = "PanopticDeepLabInsEmbedHead"
    head.IN_FEATURES = ["res2", "res3", "res5"]
    head.PROJECT_FEATURES = ["res2", "res3"]
    head.PROJECT_CHANNELS = [32, 64]
    head.ASPP_CHANNELS = 256
    head.ASPP_DILATIONS = [6, 12, 18]
    head.ASPP_DROPOUT = 0.1
    head.HEAD_CHANNELS = 32
    head.CONVS_DIM = 128
    head.COMMON_STRIDE = 4
    head.NORM = "SyncBN"
    head.CENTER_LOSS_WEIGHT = 200.0
    head.OFFSET_LOSS_WEIGHT = 0.01
    cfg.MODEL.PANOPTIC_DEEPLAB = post = CN()
    # Stuff regions smaller than this area are dropped.
    post.STUFF_AREA = 2048
    post.CENTER_THRESHOLD = 0.1
    post.NMS_KERNEL = 7
    post.TOP_K_INSTANCE = 200
    post.PREDICT_INSTANCES = True
    post.USE_DEPTHWISE_SEPARABLE_CONV = False
    # Pads every image to a multiple of this size when positive, so that the ASPP pooling
    # size divides the image size.
    post.SIZE_DIVISIBILITY = -1
    # Skips post-processing and evaluation to time the network alone.
    post.BENCHMARK_NETWORK_SPEED = False
