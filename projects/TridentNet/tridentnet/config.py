# Copyright (c) Facebook, Inc. and its affiliates.
from detectron2.config import CfgNode as CN


def add_tridentnet_config(cfg):
    cfg.MODEL.TRIDENT = CN()
    cfg.MODEL.TRIDENT.NUM_BRANCH = 3
    cfg.MODEL.TRIDENT.BRANCH_DILATIONS = [1, 2, 3]
    # The stage built from trident blocks.
    cfg.MODEL.TRIDENT.TRIDENT_STAGE = "res4"
    # The single branch used in inference (TridentNet Fast); -1 merges the results of all.
    cfg.MODEL.TRIDENT.TEST_BRANCH_IDX = 1
