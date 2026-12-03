"""
Functions that change, in place, the configs of one model into those of a variant of it.
Config files import them; this file itself defines no config.
"""
from functools import partial

from detectron2.config.lazy import LazyCall as L
from detectron2.data.detection_utils import get_fed_loss_cls_weights
from detectron2.data.samplers.distributed_sampler import RepeatFactorTrainingSampler
from detectron2.evaluation.lvis_evaluation import LVISEvaluator
from detectron2.layers.shape_spec import ShapeSpec
from detectron2.modeling.backbone.vit import get_vit_lr_decay_rate
from detectron2.modeling.box_regression import Box2BoxTransform
from detectron2.modeling.matcher import Matcher
from detectron2.modeling.roi_heads.box_head import FastRCNNConvFCHead
from detectron2.modeling.roi_heads.cascade_rcnn import CascadeROIHeads
from detectron2.modeling.roi_heads.fast_rcnn import FastRCNNOutputLayers


def to_cascade_rcnn(roi_heads, **box_predictor_args):
    """Mask R-CNN ROI heads -> 3-stage Cascade ROI heads; the arguments go to every box predictor."""
    # arguments that don't exist for Cascade R-CNN
    for k in ["box_head", "box_predictor", "proposal_matcher"]:
        roi_heads.pop(k)
    roi_heads.update(
        _target_=CascadeROIHeads,
        box_heads=[
            L(FastRCNNConvFCHead)(
                input_shape=ShapeSpec(channels=256, height=7, width=7),
                conv_dims=[256, 256, 256, 256],
                fc_dims=[1024],
                conv_norm="LN",
            )
            for _ in range(3)
        ],
        box_predictors=[
            L(FastRCNNOutputLayers)(
                **{
                    "input_shape": ShapeSpec(channels=1024),
                    "test_score_thresh": 0.05,
                    "box2box_transform": L(Box2BoxTransform)(weights=(w1, w1, w2, w2)),
                    "cls_agnostic_bbox_reg": True,
                    "num_classes": "${...num_classes}",
                    **box_predictor_args,
                }
            )
            for (w1, w2) in [(10, 5), (20, 10), (30, 15)]
        ],
        proposal_matchers=[
            L(Matcher)(thresholds=[th], labels=[0, 1], allow_low_quality_matches=False)
            for th in [0.5, 0.6, 0.7]
        ],
    )


def lvis_box_predictor_args(dataloader):
    return dict(
        test_score_thresh=0.02,
        test_topk_per_image=300,
        use_sigmoid_ce=True,
        use_fed_loss=True,
        get_fed_loss_cls_weights=lambda: get_fed_loss_cls_weights(
            dataloader.train.dataset.names, 0.5
        ),
    )


def to_lvis(dataloader, model):
    """COCO data and model -> LVIS v1 with repeat factor sampling and federated loss."""
    dataloader.train.dataset.names = "lvis_v1_train"
    dataloader.train.sampler = L(RepeatFactorTrainingSampler)(
        repeat_factors=L(RepeatFactorTrainingSampler.repeat_factors_from_category_frequency)(
            dataset_dicts="${dataloader.train.dataset}", repeat_thresh=0.001
        )
    )
    dataloader.test.dataset.names = "lvis_v1_val"
    dataloader.evaluator = L(LVISEvaluator)(
        dataset_name="${..test.dataset.names}",
        max_dets_per_image=300,
    )
    roi_heads = model.roi_heads
    roi_heads.num_classes = 1203
    box_predictors = (
        roi_heads.box_predictors if "box_predictors" in roi_heads else [roi_heads.box_predictor]
    )
    for box_predictor in box_predictors:
        box_predictor.update(lvis_box_predictor_args(dataloader))


def rescale_schedule(train, lr_multiplier, numerator, denominator):
    """Scales the number of iterations and the milestones; the warmup length is left as it is."""
    train.max_iter = train.max_iter * numerator // denominator
    lr_multiplier.scheduler.milestones = [
        milestone * numerator // denominator for milestone in lr_multiplier.scheduler.milestones
    ]
    lr_multiplier.scheduler.num_updates = train.max_iter


def _to_vit(model, train, optimizer, checkpoint, embed_dim, depth, drop_path_rate, lr_decay_rate):
    train.init_checkpoint = (
        f"detectron2://ImageNetPretrained/MAE/{checkpoint}?matching_heuristics=True"
    )
    net = model.backbone.net
    net.embed_dim = embed_dim
    net.depth = depth
    net.num_heads = 16
    net.drop_path_rate = drop_path_rate
    # the last block of each quarter of the blocks uses global attention
    net.window_block_indexes = [i for i in range(depth) if (i + 1) % (depth // 4) != 0]
    optimizer.params.lr_factor_func = partial(
        get_vit_lr_decay_rate, lr_decay_rate=lr_decay_rate, num_layers=depth
    )


def to_vit_large(model, train, optimizer):
    _to_vit(model, train, optimizer, "mae_pretrain_vit_large.pth", 1024, 24, 0.4, 0.8)


def to_vit_huge(model, train, optimizer, drop_path_rate):
    _to_vit(
        model, train, optimizer, "mae_pretrain_vit_huge_p14to16.pth", 1280, 32, drop_path_rate, 0.9
    )
    optimizer.params.overrides = {}
    optimizer.params.weight_decay_norm = None


def to_mvitv2_large(model, train):
    model.backbone.bottom_up.update(
        embed_dim=144, depth=48, num_heads=2, last_block_indexes=(1, 7, 43, 47), drop_path_rate=0.5
    )
    train.init_checkpoint = "detectron2://ImageNetPretrained/mvitv2/MViTv2_L_in21k.pyth"


def to_mvitv2_huge(model, train):
    model.backbone.bottom_up.update(
        embed_dim=192,
        depth=80,
        num_heads=3,
        last_block_indexes=(3, 11, 71, 79),
        drop_path_rate=0.6,
        use_act_checkpoint=True,
    )
    train.init_checkpoint = "detectron2://ImageNetPretrained/mvitv2/MViTv2_H_in21k.pyth"
