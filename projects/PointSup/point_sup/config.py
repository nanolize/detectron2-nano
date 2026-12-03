# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved


def add_point_sup_config(cfg):
    cfg.INPUT.POINT_SUP = False
    # Number of points sampled per instance in each iteration; 0 uses all of them.
    cfg.INPUT.SAMPLE_POINTS = 0
