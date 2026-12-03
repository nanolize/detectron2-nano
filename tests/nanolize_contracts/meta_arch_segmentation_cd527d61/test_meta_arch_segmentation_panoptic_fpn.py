# Copyright (c) Facebook, Inc. and its affiliates.
import logging
import pytest
import torch
from torch import nn

import detectron2.modeling as modeling
import detectron2.modeling.meta_arch as meta_arch
from detectron2.config import get_cfg
from detectron2.modeling import Backbone, GeneralizedRCNN, build_model
from detectron2.modeling.meta_arch.panoptic_fpn import PanopticFPN
from detectron2.structures import Boxes, Instances


class PassThroughBackbone(Backbone):
    """Returns the (normalized, padded) image batch as its only feature."""

    def __init__(self, divisibility=0):
        super().__init__()
        self.divisibility = divisibility
        self.seen = []

    def forward(self, x):
        self.seen.append(x)
        return {"feat": x}

    @property
    def size_divisibility(self):
        return self.divisibility


class FixedSemSegHead(nn.Module):
    """Predicts fixed logits in inference and a fixed loss in training."""

    def __init__(self, logits=None, ignore_value=255):
        super().__init__()
        self.ignore_value = ignore_value
        self.logits = logits
        self.calls = []

    def forward(self, features, targets=None):
        self.calls.append((features, targets))
        if self.training:
            return None, {"loss_sem_seg": torch.tensor(1.5)}
        return self.logits, {}


class FixedProposals(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, images, features, gt_instances=None):
        self.calls.append((images, features, gt_instances))
        return ["proposals of image 0"], {"loss_rpn_cls": torch.tensor(0.25)}


class FixedROIHeads(nn.Module):
    def __init__(self, results=None):
        super().__init__()
        self.results = results
        self.calls = []

    def forward(self, images, features, proposals, targets=None):
        self.calls.append((images, features, proposals, targets))
        return self.results, {"loss_cls": torch.tensor(0.5), "loss_mask": torch.tensor(0.75)}


def logits_for(labels, num_classes=4):
    """Logits (1, K, H, W) whose argmax over the classes is the label map."""
    labels = torch.tensor(labels)
    logits = torch.zeros(1, num_classes, *labels.shape)
    logits.scatter_(1, labels[None, None], 10.0)
    return logits


def instances_for(height, width, masks, scores, classes):
    """Detections whose boxes span the image, so that each mask is pasted as it is."""
    count = len(scores)
    result = Instances((height, width))
    result.pred_boxes = Boxes(torch.tensor([[0.0, 0.0, width, height]] * count).reshape(-1, 4))
    result.scores = torch.tensor(scores, dtype=torch.float32)
    result.pred_classes = torch.tensor(classes, dtype=torch.int64)
    if count == 0:
        result.pred_masks = torch.zeros(0, 1, 2, 2)
    else:
        result.pred_masks = torch.tensor(masks, dtype=torch.float32).reshape(
            count, 1, height, width
        )
    return result


def rect(height, width, y0, y1, x0, x1):
    return [
        [1 if (y0 <= y < y1 and x0 <= x < x1) else 0 for x in range(width)] for y in range(height)
    ]


def panoptic_model(labels, detections, **kwargs):
    model = PanopticFPN(
        backbone=PassThroughBackbone(),
        proposal_generator=FixedProposals(),
        roi_heads=FixedROIHeads([detections]),
        sem_seg_head=FixedSemSegHead(logits_for(labels)),
        pixel_mean=(0.0, 0.0, 0.0),
        pixel_std=(1.0, 1.0, 1.0),
        **kwargs,
    )
    model.eval()
    return model


def run(labels, detections, **kwargs):
    height, width = len(labels), len(labels[0])
    model = panoptic_model(labels, detections, **kwargs)
    with torch.no_grad():
        outputs = model([{"image": torch.zeros(3, height, width)}])
    assert len(outputs) == 1
    return outputs[0]


LEFT_ONE_RIGHT_TWO = [[1, 1, 2, 2]] * 4


def test_is_a_generalized_rcnn_under_every_public_name():
    assert issubclass(PanopticFPN, GeneralizedRCNN)
    assert issubclass(modeling.PanopticFPN, GeneralizedRCNN)
    assert issubclass(meta_arch.PanopticFPN, GeneralizedRCNN)
    model = panoptic_model(LEFT_ONE_RIGHT_TWO, instances_for(4, 4, [], [], []))
    assert isinstance(model, modeling.PanopticFPN)
    assert isinstance(model, meta_arch.PanopticFPN)
    assert model.device == torch.device("cpu")


def test_inference_output_keys_and_shapes():
    detections = instances_for(4, 4, [rect(4, 4, 0, 2, 0, 2)], [0.75], [3])
    out = run(LEFT_ONE_RIGHT_TWO, detections, combine_stuff_area_thresh=1)
    assert sorted(out) == ["instances", "panoptic_seg", "sem_seg"]
    assert out["sem_seg"].shape == (4, 4, 4)
    assert out["sem_seg"].argmax(dim=0).tolist() == LEFT_ONE_RIGHT_TWO
    instances = out["instances"]
    assert isinstance(instances, Instances)
    assert instances.image_size == (4, 4)
    assert len(instances) == 1
    assert instances.scores.tolist() == [0.75]
    assert instances.pred_classes.tolist() == [3]
    assert instances.pred_masks.shape == (1, 4, 4)
    assert instances.pred_masks.dtype == torch.bool
    assert instances.pred_masks[0].int().tolist() == rect(4, 4, 0, 2, 0, 2)
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert panoptic_seg.shape == (4, 4)
    assert panoptic_seg.dtype == torch.int32
    assert panoptic_seg.tolist() == [[1, 1, 3, 3], [1, 1, 3, 3], [2, 2, 3, 3], [2, 2, 3, 3]]
    assert segments_info == [
        {"id": 1, "isthing": True, "score": 0.75, "category_id": 3, "instance_id": 0},
        {"id": 2, "isthing": False, "category_id": 1, "area": 4},
        {"id": 3, "isthing": False, "category_id": 2, "area": 8},
    ]


def test_instances_are_added_by_descending_score():
    masks = [rect(4, 4, 0, 1, 0, 4), rect(4, 4, 3, 4, 0, 4), rect(4, 4, 1, 2, 0, 4)]
    detections = instances_for(4, 4, masks, [0.625, 0.875, 0.75], [5, 6, 7])
    out = run([[0] * 4] * 4, detections)
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert panoptic_seg.tolist() == [[3, 3, 3, 3], [2, 2, 2, 2], [0, 0, 0, 0], [1, 1, 1, 1]]
    assert segments_info == [
        {"id": 1, "isthing": True, "score": 0.875, "category_id": 6, "instance_id": 1},
        {"id": 2, "isthing": True, "score": 0.75, "category_id": 7, "instance_id": 2},
        {"id": 3, "isthing": True, "score": 0.625, "category_id": 5, "instance_id": 0},
    ]


def test_instance_score_threshold_is_inclusive():
    masks = [rect(4, 4, 0, 1, 0, 4), rect(4, 4, 1, 2, 0, 4), rect(4, 4, 2, 3, 0, 4)]
    scores = [0.75, 0.5, 0.25]
    # default threshold 0.5: a score of exactly 0.5 is kept, 0.25 is not
    out = run([[0] * 4] * 4, instances_for(4, 4, masks, scores, [1, 2, 3]))
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert [s["instance_id"] for s in segments_info] == [0, 1]
    assert [s["score"] for s in segments_info] == [0.75, 0.5]
    assert panoptic_seg.tolist() == [[1] * 4, [2] * 4, [0] * 4, [0] * 4]
    # the raw detections are all still returned
    assert out["instances"].scores.tolist() == scores

    out = run(
        [[0] * 4] * 4,
        instances_for(4, 4, masks, scores, [1, 2, 3]),
        combine_instances_score_thresh=0.25,
    )
    assert [s["instance_id"] for s in out["panoptic_seg"][1]] == [0, 1, 2]

    out = run(
        [[0] * 4] * 4,
        instances_for(4, 4, masks, scores, [1, 2, 3]),
        combine_instances_score_thresh=0.8,
    )
    assert out["panoptic_seg"][1] == []
    assert out["panoptic_seg"][0].tolist() == [[0] * 4] * 4


def test_overlap_threshold_drops_or_trims_an_instance():
    first = rect(4, 4, 0, 2, 0, 4)  # rows 0-1, score 0.875
    half = rect(4, 4, 1, 3, 0, 4)  # rows 1-2: exactly half of it is taken
    most = rect(4, 4, 0, 3, 0, 4)  # rows 0-2: two thirds of it are taken

    # an overlap of exactly the threshold (0.5) is kept, and only its free part is painted
    out = run([[0] * 4] * 4, instances_for(4, 4, [first, half], [0.875, 0.75], [1, 2]))
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert panoptic_seg.tolist() == [[1] * 4, [1] * 4, [2] * 4, [0] * 4]
    assert [(s["id"], s["instance_id"]) for s in segments_info] == [(1, 0), (2, 1)]

    # more than the threshold: dropped entirely
    out = run([[0] * 4] * 4, instances_for(4, 4, [first, most], [0.875, 0.75], [1, 2]))
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert panoptic_seg.tolist() == [[1] * 4, [1] * 4, [0] * 4, [0] * 4]
    assert [(s["id"], s["instance_id"]) for s in segments_info] == [(1, 0)]

    # a larger threshold keeps it
    out = run(
        [[0] * 4] * 4,
        instances_for(4, 4, [first, most], [0.875, 0.75], [1, 2]),
        combine_overlap_thresh=0.7,
    )
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert panoptic_seg.tolist() == [[1] * 4, [1] * 4, [2] * 4, [0] * 4]
    assert [(s["id"], s["instance_id"]) for s in segments_info] == [(1, 0), (2, 1)]

    # a smaller threshold drops the half-covered one too
    out = run(
        [[0] * 4] * 4,
        instances_for(4, 4, [first, half], [0.875, 0.75], [1, 2]),
        combine_overlap_thresh=0.4,
    )
    assert [(s["id"], s["instance_id"]) for s in out["panoptic_seg"][1]] == [(1, 0)]


def test_empty_and_dropped_instances_leave_no_gap_in_ids():
    empty = [[0] * 4] * 4
    masks = [rect(4, 4, 0, 1, 0, 4), empty, rect(4, 4, 0, 1, 0, 4), rect(4, 4, 3, 4, 0, 2)]
    detections = instances_for(4, 4, masks, [0.875, 0.75, 0.625, 0.5], [1, 2, 3, 4])
    out = run([[3] * 4] * 4, detections, combine_stuff_area_thresh=0)
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert panoptic_seg.tolist() == [[1, 1, 1, 1], [3, 3, 3, 3], [3, 3, 3, 3], [2, 2, 3, 3]]
    assert segments_info == [
        {"id": 1, "isthing": True, "score": 0.875, "category_id": 1, "instance_id": 0},
        {"id": 2, "isthing": True, "score": 0.5, "category_id": 4, "instance_id": 3},
        {"id": 3, "isthing": False, "category_id": 3, "area": 10},
    ]


def test_stuff_area_threshold_and_thing_label_zero():
    labels = [[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 2, 2], [3, 3, 3, 2]]
    no_detections = [(4, 4, [], [], [])]

    def stuff(**kwargs):
        out = run(labels, instances_for(*no_detections[0]), **kwargs)
        return out["panoptic_seg"][0].tolist(), out["panoptic_seg"][1]

    # semantic label 0 stands for the things and never becomes a segment
    seg, info = stuff(combine_stuff_area_thresh=0)
    assert seg == [[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 2, 2], [3, 3, 3, 2]]
    assert info == [
        {"id": 1, "isthing": False, "category_id": 1, "area": 6},
        {"id": 2, "isthing": False, "category_id": 2, "area": 3},
        {"id": 3, "isthing": False, "category_id": 3, "area": 3},
    ]
    # an area equal to the threshold is kept, a smaller one is not
    seg, info = stuff(combine_stuff_area_thresh=6)
    assert seg == [[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]]
    assert info == [{"id": 1, "isthing": False, "category_id": 1, "area": 6}]
    seg, info = stuff(combine_stuff_area_thresh=7)
    assert seg == [[0] * 4] * 4
    assert info == []
    # the default threshold is 4096 pixels
    seg, info = stuff()
    assert seg == [[0] * 4] * 4
    assert info == []


def test_stuff_area_counts_only_pixels_free_of_things():
    labels = [[1, 1, 1, 1], [1, 1, 1, 1], [2, 2, 2, 2], [2, 2, 2, 2]]
    detections = [rect(4, 4, 0, 3, 0, 2)]  # covers 4 pixels of label 1 and 2 of label 2
    out = run(labels, instances_for(4, 4, detections, [0.75], [9]), combine_stuff_area_thresh=5)
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert panoptic_seg.tolist() == [[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 2, 2], [2, 2, 2, 2]]
    assert segments_info == [
        {"id": 1, "isthing": True, "score": 0.75, "category_id": 9, "instance_id": 0},
        {"id": 2, "isthing": False, "category_id": 2, "area": 6},
    ]


def test_default_stuff_threshold_on_a_64_pixel_square():
    def stuff_info(height, width):
        labels = [[3] * width] * height
        return run(labels, instances_for(height, width, [], [], []))["panoptic_seg"]

    panoptic_seg, segments_info = stuff_info(64, 64)
    assert segments_info == [{"id": 1, "isthing": False, "category_id": 3, "area": 4096}]
    assert panoptic_seg.shape == (64, 64)
    assert int(panoptic_seg.min()) == 1 and int(panoptic_seg.max()) == 1

    panoptic_seg, segments_info = stuff_info(64, 63)
    assert segments_info == []
    assert int(panoptic_seg.max()) == 0


def test_requested_output_size_rescales_all_results():
    labels = [[1, 1, 2, 2]] * 4
    # a detection that covers the whole image, pasted at the requested size
    detections = instances_for(4, 4, [rect(4, 4, 0, 4, 0, 4)], [0.75], [3])
    model = panoptic_model(labels, detections, combine_stuff_area_thresh=1)
    with torch.no_grad():
        out = model([{"image": torch.zeros(3, 4, 4), "height": 8, "width": 12}])[0]
    assert out["sem_seg"].shape == (4, 8, 12)
    assert out["sem_seg"].argmax(dim=0).tolist() == [[1] * 6 + [2] * 6] * 8
    assert out["instances"].image_size == (8, 12)
    assert out["instances"].pred_masks.shape == (1, 8, 12)
    assert out["instances"].pred_boxes.tensor.tolist() == [[0.0, 0.0, 12.0, 8.0]]
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert panoptic_seg.shape == (8, 12)
    assert segments_info[0] == {
        "id": 1,
        "isthing": True,
        "score": 0.75,
        "category_id": 3,
        "instance_id": 0,
    }
    assert panoptic_seg[2:6, 3:9].tolist() == [[1] * 6] * 4

    # without detections the stuff areas are counted at the requested size
    model = panoptic_model(labels, instances_for(4, 4, [], [], []), combine_stuff_area_thresh=1)
    with torch.no_grad():
        out = model([{"image": torch.zeros(3, 4, 4), "height": 8, "width": 12}])[0]
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert len(out["instances"]) == 0
    assert panoptic_seg.tolist() == [[1] * 6 + [2] * 6] * 8
    assert segments_info == [
        {"id": 1, "isthing": False, "category_id": 1, "area": 48},
        {"id": 2, "isthing": False, "category_id": 2, "area": 48},
    ]


def test_inference_without_postprocess_returns_raw_outputs():
    labels = [[1, 1, 2, 2]] * 4
    detections = instances_for(4, 4, [rect(4, 4, 0, 2, 0, 2)], [0.75], [3])
    model = panoptic_model(labels, detections)
    with torch.no_grad():
        result = model.inference([{"image": torch.zeros(3, 4, 4), "height": 8, "width": 12}], False)
    assert len(result) == 2
    detector_results, sem_seg_results = result
    assert len(detector_results) == 1
    raw = detector_results[0]
    assert raw.image_size == (4, 4)
    assert raw.pred_masks.shape == (1, 1, 4, 4)
    assert raw.scores.tolist() == [0.75]
    assert torch.equal(sem_seg_results, logits_for(labels))
    # the keyword form, and the default, which post-processes as forward() does in eval mode
    with torch.no_grad():
        result = model.inference([{"image": torch.zeros(3, 4, 4)}], do_postprocess=False)
    assert torch.equal(result[1], logits_for(labels))

    model = panoptic_model(labels, instances_for(4, 4, [rect(4, 4, 0, 2, 0, 2)], [0.75], [3]))
    with torch.no_grad():
        by_inference = model.inference([{"image": torch.zeros(3, 4, 4)}])
    model = panoptic_model(labels, instances_for(4, 4, [rect(4, 4, 0, 2, 0, 2)], [0.75], [3]))
    with torch.no_grad():
        by_forward = model([{"image": torch.zeros(3, 4, 4)}])
    assert sorted(by_inference[0]) == ["instances", "panoptic_seg", "sem_seg"]
    assert by_inference[0]["panoptic_seg"][1] == by_forward[0]["panoptic_seg"][1]
    assert by_inference[0]["panoptic_seg"][1] == [
        {"id": 1, "isthing": True, "score": 0.75, "category_id": 3, "instance_id": 0}
    ]
    assert torch.equal(by_inference[0]["panoptic_seg"][0], by_forward[0]["panoptic_seg"][0])
    assert torch.equal(by_inference[0]["sem_seg"], by_forward[0]["sem_seg"])


def test_inference_normalizes_and_pads_the_images():
    backbone = PassThroughBackbone(divisibility=4)
    head = FixedSemSegHead(torch.zeros(1, 2, 4, 8))
    proposals = FixedProposals()
    roi_heads = FixedROIHeads([instances_for(3, 5, [], [], [])])
    model = PanopticFPN(
        backbone=backbone,
        proposal_generator=proposals,
        roi_heads=roi_heads,
        sem_seg_head=head,
        pixel_mean=[1.0, 2.0, 3.0],
        pixel_std=[2.0, 4.0, 8.0],
    )
    model.eval()
    image = torch.stack([torch.full((3, 5), v) for v in (5.0, 10.0, 19.0)])
    with torch.no_grad():
        out = model([{"image": image}])
    assert len(backbone.seen) == 1
    batch = backbone.seen[0]
    assert batch.shape == (1, 3, 4, 8)
    assert torch.equal(batch[0, :, :3, :5], torch.full((3, 3, 5), 2.0))
    assert torch.equal(batch[0, :, 3:, :], torch.zeros(3, 1, 8))
    assert torch.equal(batch[0, :, :, 5:], torch.zeros(3, 4, 3))
    # the head gets the backbone's features and no targets, the detector no ground truth
    features, targets = head.calls[0]
    assert sorted(features) == ["feat"]
    assert torch.equal(features["feat"], batch)
    assert targets is None
    assert proposals.calls[0][2] is None
    assert roi_heads.calls[0][2] == ["proposals of image 0"]
    assert roi_heads.calls[0][3] is None
    assert roi_heads.calls[0][0].image_sizes == [(3, 5)]
    # the padded logits are cropped back to the image
    assert out[0]["sem_seg"].shape == (2, 3, 5)
    assert out[0]["panoptic_seg"][0].shape == (3, 5)


def training_model(divisibility=0, ignore_value=255):
    model = PanopticFPN(
        backbone=PassThroughBackbone(divisibility=divisibility),
        proposal_generator=FixedProposals(),
        roi_heads=FixedROIHeads([]),
        sem_seg_head=FixedSemSegHead(ignore_value=ignore_value),
        pixel_mean=(0.0, 0.0, 0.0),
        pixel_std=(1.0, 1.0, 1.0),
    )
    assert model.training
    return model


def test_training_forward_merges_all_losses():
    model = training_model(divisibility=4, ignore_value=7)
    gt = Instances((3, 5))
    gt.gt_boxes = Boxes(torch.tensor([[0.0, 0.0, 2.0, 2.0]]))
    gt.gt_classes = torch.tensor([1])
    sem_seg = torch.tensor([[0, 1, 2, 0, 1]] * 3)
    losses = model([{"image": torch.zeros(3, 3, 5), "sem_seg": sem_seg, "instances": gt}])
    assert {name: value.item() for name, value in losses.items()} == {
        "loss_sem_seg": 1.5,
        "loss_rpn_cls": 0.25,
        "loss_cls": 0.5,
        "loss_mask": 0.75,
    }
    children = dict(model.named_children())
    features, targets = children["sem_seg_head"].calls[0]
    assert features["feat"].shape == (1, 3, 4, 8)
    # the ground truth is padded like the images, with the head's ignore value
    assert targets.shape == (1, 4, 8)
    assert targets[0].tolist() == [
        [0, 1, 2, 0, 1, 7, 7, 7],
        [0, 1, 2, 0, 1, 7, 7, 7],
        [0, 1, 2, 0, 1, 7, 7, 7],
        [7, 7, 7, 7, 7, 7, 7, 7],
    ]
    proposal_call = children["proposal_generator"].calls[0]
    assert len(proposal_call[2]) == 1
    assert proposal_call[2][0].gt_classes.tolist() == [1]
    roi_call = children["roi_heads"].calls[0]
    assert roi_call[2] == ["proposals of image 0"]
    assert roi_call[3][0].gt_boxes.tensor.tolist() == [[0.0, 0.0, 2.0, 2.0]]


def test_training_forward_requires_sem_seg_ground_truth():
    model = training_model()
    gt = Instances((4, 4))
    gt.gt_boxes = Boxes(torch.zeros(0, 4))
    gt.gt_classes = torch.zeros(0, dtype=torch.int64)
    with pytest.raises(AssertionError):
        model([{"image": torch.zeros(3, 4, 4), "instances": gt}])


def small_panoptic_cfg():
    cfg = get_cfg()
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.META_ARCHITECTURE = "PanopticFPN"
    cfg.MODEL.BACKBONE.NAME = "build_resnet_fpn_backbone"
    cfg.MODEL.RESNETS.DEPTH = 18
    cfg.MODEL.RESNETS.RES2_OUT_CHANNELS = 64
    cfg.MODEL.RESNETS.OUT_FEATURES = ["res2", "res3", "res4", "res5"]
    cfg.MODEL.FPN.IN_FEATURES = ["res2", "res3", "res4", "res5"]
    cfg.MODEL.FPN.OUT_CHANNELS = 32
    cfg.MODEL.MASK_ON = True
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[32], [64], [128], [256], [512]]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.5, 1.0, 2.0]]
    cfg.MODEL.RPN.IN_FEATURES = ["p2", "p3", "p4", "p5", "p6"]
    cfg.MODEL.RPN.PRE_NMS_TOPK_TEST = 20
    cfg.MODEL.RPN.POST_NMS_TOPK_TEST = 8
    cfg.MODEL.ROI_HEADS.NAME = "StandardROIHeads"
    cfg.MODEL.ROI_HEADS.IN_FEATURES = ["p2", "p3", "p4", "p5"]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 4
    cfg.MODEL.ROI_BOX_HEAD.NAME = "FastRCNNConvFCHead"
    cfg.MODEL.ROI_BOX_HEAD.NUM_FC = 1
    cfg.MODEL.ROI_BOX_HEAD.FC_DIM = 16
    cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION = 7
    cfg.MODEL.ROI_MASK_HEAD.NAME = "MaskRCNNConvUpsampleHead"
    cfg.MODEL.ROI_MASK_HEAD.NUM_CONV = 1
    cfg.MODEL.ROI_MASK_HEAD.CONV_DIM = 8
    cfg.MODEL.ROI_MASK_HEAD.POOLER_RESOLUTION = 14
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 5
    cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM = 32
    cfg.TEST.DETECTIONS_PER_IMAGE = 4
    return cfg


def test_from_config_builds_the_head_and_reads_the_combine_options():
    cfg = small_panoptic_cfg()
    cfg.MODEL.PANOPTIC_FPN.COMBINE.STUFF_AREA_LIMIT = 0
    cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = 2.0
    model = build_model(cfg)
    assert isinstance(model, PanopticFPN)
    assert isinstance(model, GeneralizedRCNN)
    assert model.device == torch.device("cpu")
    state = model.state_dict()
    assert state["sem_seg_head.predictor.weight"].shape == (5, 32, 1, 1)
    assert state["sem_seg_head.p2.0.weight"].shape == (32, 32, 3, 3)
    assert "sem_seg_head.p5.4.weight" in state
    assert "sem_seg_head.p5.6.weight" not in state

    model.eval()
    torch.manual_seed(0)
    image = torch.rand(3, 64, 64) * 255
    with torch.no_grad():
        out = model([{"image": image, "height": 32, "width": 48}])[0]
    assert out["sem_seg"].shape == (5, 32, 48)
    panoptic_seg, segments_info = out["panoptic_seg"]
    assert panoptic_seg.shape == (32, 48)
    # no score reaches a threshold of 2 and no stuff area is too small for a limit of 0:
    # the segments are exactly the semantic labels other than 0, in ascending order
    semantic = out["sem_seg"].argmax(dim=0)
    expected_info = []
    expected_seg = torch.zeros(32, 48, dtype=torch.int32)
    for label in sorted(set(semantic.flatten().tolist()) - {0}):
        expected_info.append(
            {
                "id": len(expected_info) + 1,
                "isthing": False,
                "category_id": label,
                "area": int((semantic == label).sum()),
            }
        )
        expected_seg[semantic == label] = len(expected_info)
    assert segments_info == expected_info
    assert torch.equal(panoptic_seg, expected_seg)

    # the same weights with the default options (score 0.5, stuff limit 4096): no stuff segment
    default = build_model(small_panoptic_cfg())
    default.load_state_dict(model.state_dict())
    default.eval()
    with torch.no_grad():
        out = default([{"image": image, "height": 32, "width": 48}])[0]
    assert [s for s in out["panoptic_seg"][1] if not s["isthing"]] == []
    assert all(s["score"] >= 0.5 for s in out["panoptic_seg"][1])


def test_from_config_warns_about_deprecated_options(caplog):
    with caplog.at_level(logging.WARNING):
        PanopticFPN(small_panoptic_cfg())
    assert [r for r in caplog.records if "PANOPTIC_FPN" in r.getMessage()] == []

    cfg = small_panoptic_cfg()
    cfg.MODEL.PANOPTIC_FPN.COMBINE.ENABLED = False
    cfg.MODEL.PANOPTIC_FPN.INSTANCE_LOSS_WEIGHT = 0.5
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model = PanopticFPN(cfg)
    assert isinstance(model, PanopticFPN)
    messages = [r.getMessage() for r in caplog.records if "PANOPTIC_FPN" in r.getMessage()]
    assert messages == [
        "PANOPTIC_FPN.COMBINED.ENABLED is no longer used. "
        " model.inference(do_postprocess=) should be used to toggle postprocessing.",
        "PANOPTIC_FPN.INSTANCE_LOSS_WEIGHT should be replaced by weights on each ROI head.",
    ]
    levels = [r.levelno for r in caplog.records if "PANOPTIC_FPN" in r.getMessage()]
    assert levels == [logging.WARNING, logging.WARNING]
