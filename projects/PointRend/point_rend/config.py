# Copyright (c) Facebook, Inc. and its affiliates.
from detectron2.config import CfgNode as CN


def add_pointrend_config(cfg):
    # Random crops are retried until no single category covers more than this share of the crop.
    cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA = 1.0
    # SSD color augmentation when training semantic segmentation.
    cfg.INPUT.COLOR_AUG_SSD = False

    coarse = cfg.MODEL.ROI_MASK_HEAD
    coarse.IN_FEATURES = ("p2",)
    coarse.FC_DIM = 1024
    coarse.NUM_FC = 2
    # Side of the coarse mask prediction.
    coarse.OUTPUT_SIDE_RESOLUTION = 7
    coarse.POINT_HEAD_ON = False

    cfg.MODEL.POINT_HEAD = point = CN()
    point.NAME = "StandardPointHead"
    point.NUM_CLASSES = 80
    point.IN_FEATURES = ("p2",)
    point.TRAIN_NUM_POINTS = 14 * 14
    # `k` and `beta` of the paper.
    point.OVERSAMPLE_RATIO = 3
    point.IMPORTANCE_SAMPLE_RATIO = 0.75
    point.SUBDIVISION_STEPS = 5
    # Maximum number of points refined at each subdivision step.
    point.SUBDIVISION_NUM_POINTS = 28 * 28
    point.FC_DIM = 256
    point.NUM_FC = 3
    point.CLS_AGNOSTIC_MASK = False
    # Feeds the coarse prediction to every layer of the point MLP.
    point.COARSE_PRED_EACH_LAYER = True
    point.COARSE_SEM_SEG_HEAD_NAME = "SemSegFPNHead"

    cfg.MODEL.IMPLICIT_POINTREND = implicit = CN()
    implicit.IMAGE_FEATURE_ENABLED = True
    implicit.POS_ENC_ENABLED = True
    implicit.PARAMS_L2_REGULARIZER = 0.00001
