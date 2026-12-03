import numpy as np
import pytest
import torch
from torch import nn

from detectron2.config import get_cfg
from detectron2.modeling import Backbone, GeneralizedRCNN
from detectron2.modeling.meta_arch import rcnn
from detectron2.structures import Boxes, ImageList, Instances
from detectron2.utils.events import EventStorage


class TinyBackbone(Backbone):
    """Returns the sum over channels as its only feature map."""

    def __init__(self, divisibility=0, constraints=None):
        super().__init__()
        self.divisibility = divisibility
        self.constraints = {} if constraints is None else constraints
        self.seen = []

    @property
    def size_divisibility(self):
        return self.divisibility

    @property
    def padding_constraints(self):
        return self.constraints

    def forward(self, x):
        self.seen.append(x)
        return {"feat": x.sum(dim=1, keepdim=True)}


class TinyProposals(nn.Module):
    """One proposal per image that covers the left half of the image."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, images, features, gt_instances=None):
        self.calls.append((images, features, gt_instances))
        proposals = []
        for height, width in images.image_sizes:
            boxes = Boxes(torch.tensor([[0.0, 0.0, width / 2, float(height)]]))
            proposals.append(
                Instances(
                    (height, width), proposal_boxes=boxes, objectness_logits=torch.tensor([2.5])
                )
            )
        losses = {"loss_rpn_cls": torch.tensor(0.25), "loss_rpn_loc": torch.tensor(0.5)}
        return proposals, losses


class TinyHeads(nn.Module):
    """Turns every proposal into a detection of class 7."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self.given = []

    def forward(self, images, features, proposals, targets=None):
        self.calls.append((images, features, proposals, targets))
        if self.training:
            return [], {"loss_cls": torch.tensor(1.0), "loss_box_reg": torch.tensor(2.0)}
        results = []
        for prop in proposals:
            results.append(
                Instances(
                    prop.image_size,
                    pred_boxes=Boxes(prop.proposal_boxes.tensor.clone()),
                    scores=torch.full((len(prop),), 0.75),
                    pred_classes=torch.full((len(prop),), 7, dtype=torch.int64),
                )
            )
        return results, {}

    def forward_with_given_boxes(self, features, instances):
        self.given.append((features, instances))
        for inst in instances:
            inst.set("pred_keypoints", torch.ones(len(inst), 1, 3))
        return instances


class RecordingStorage(EventStorage):
    def __init__(self, start_iter=0):
        super().__init__(start_iter)
        self.images = []

    def put_image(self, img_name, img_tensor):
        self.images.append((img_name, img_tensor))
        super().put_image(img_name, img_tensor)


MEAN = [1.0, 2.0, 3.0]
STD = [2.0, 4.0, 8.0]
VIS_NAME = "Left: GT bounding boxes;  Right: Predicted proposals"


def make_model(with_proposals=True, **kwargs):
    kwargs.setdefault("backbone", TinyBackbone())
    kwargs.setdefault("pixel_mean", MEAN)
    kwargs.setdefault("pixel_std", STD)
    return GeneralizedRCNN(
        proposal_generator=TinyProposals() if with_proposals else None,
        roi_heads=TinyHeads(),
        **kwargs,
    )


def image_a():
    return torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)


def image_b():
    return torch.full((3, 4, 2), 9.0)


def gt_instances(height=16, width=24):
    return Instances(
        (height, width),
        gt_boxes=Boxes(torch.tensor([[1.0, 1.0, 5.0, 5.0]])),
        gt_classes=torch.tensor([0]),
    )


def test_constructor_defaults():
    model = make_model()
    assert isinstance(model, nn.Module)
    assert isinstance(model, rcnn.GeneralizedRCNN)
    assert model.training is True
    assert model.device == torch.device("cpu")
    assert model.input_format is None
    assert model.vis_period == 0
    assert tuple(model.pixel_mean.shape) == (3, 1, 1)
    assert model.pixel_mean.flatten().tolist() == MEAN
    assert model.pixel_std.flatten().tolist() == STD
    # the normalization constants are buffers that are not saved with the weights
    assert sorted(name for name, _ in model.named_buffers()) == ["pixel_mean", "pixel_std"]
    assert list(model.state_dict()) == []


def test_constructor_rejects_mean_and_std_of_different_lengths():
    with pytest.raises(AssertionError, match="have different shapes!"):
        make_model(pixel_mean=[1.0, 2.0], pixel_std=[1.0])


def test_constructor_requires_input_format_for_visualization():
    with pytest.raises(AssertionError, match="input_format is required for visualization!"):
        make_model(vis_period=1)
    model = make_model(vis_period=1, input_format="RGB")
    assert model.vis_period == 1
    assert model.input_format == "RGB"
    # without visualization no format is needed
    assert make_model(vis_period=0).input_format is None


def test_preprocess_image_normalizes_pads_and_batches():
    model = make_model()
    images = model.preprocess_image([{"image": image_a()}, {"image": image_b()}])
    assert isinstance(images, ImageList)
    assert len(images) == 2
    assert [tuple(s) for s in images.image_sizes] == [(2, 3), (4, 2)]
    assert tuple(images.tensor.shape) == (2, 3, 4, 3)
    # (x - mean) / std per channel, zero padded at the bottom and the right
    assert images.tensor[0].tolist() == [
        [[-0.5, 0.0, 0.5], [1.0, 1.5, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[1.0, 1.25, 1.5], [1.75, 2.0, 2.25], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[1.125, 1.25, 1.375], [1.5, 1.625, 1.75], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ]
    assert images.tensor[1, :, :, :2].tolist() == [
        [[4.0, 4.0]] * 4,
        [[1.75, 1.75]] * 4,
        [[0.75, 0.75]] * 4,
    ]
    assert images.tensor[1, :, :, 2].tolist() == [[0.0] * 4] * 3


@pytest.mark.parametrize(
    "divisibility, constraints, expected_shape",
    [
        (0, None, (1, 3, 2, 3)),
        (1, None, (1, 3, 2, 3)),
        (4, None, (1, 3, 4, 4)),
        (0, {"square_size": 8}, (1, 3, 8, 8)),
        (4, {"size_divisibility": 5}, (1, 3, 5, 5)),
    ],
)
def test_preprocess_image_follows_backbone_padding(divisibility, constraints, expected_shape):
    model = make_model(backbone=TinyBackbone(divisibility, constraints))
    images = model.preprocess_image([{"image": image_a()}])
    assert tuple(images.tensor.shape) == expected_shape
    assert [tuple(s) for s in images.image_sizes] == [(2, 3)]
    assert images.tensor[0, 0, :2, :3].tolist() == [[-0.5, 0.0, 0.5], [1.0, 1.5, 2.0]]
    assert float(images.tensor.sum()) == pytest.approx(22.875)


def test_forward_in_training_returns_all_losses():
    model = make_model()
    gt = gt_instances(2, 3)
    losses = model([{"image": image_a(), "instances": gt}])
    assert sorted(losses) == ["loss_box_reg", "loss_cls", "loss_rpn_cls", "loss_rpn_loc"]
    assert {k: float(v) for k, v in losses.items()} == {
        "loss_cls": 1.0,
        "loss_box_reg": 2.0,
        "loss_rpn_cls": 0.25,
        "loss_rpn_loc": 0.5,
    }
    # the backbone sees the normalized batch, the heads its features and the ground truth
    assert len(model.backbone.seen) == 1
    assert tuple(model.backbone.seen[0].shape) == (1, 3, 2, 3)
    assert model.backbone.seen[0][0, 0].tolist() == [[-0.5, 0.0, 0.5], [1.0, 1.5, 2.0]]
    images, features, gt_seen = model.proposal_generator.calls[0]
    assert isinstance(images, ImageList)
    assert features["feat"].tolist() == [[[[1.625, 2.5, 3.375], [4.25, 5.125, 6.0]]]]
    assert len(gt_seen) == 1
    assert gt_seen[0].gt_boxes.tensor.tolist() == [[1.0, 1.0, 5.0, 5.0]]
    _, head_features, head_proposals, head_targets = model.roi_heads.calls[0]
    assert head_features["feat"].tolist() == features["feat"].tolist()
    assert head_proposals[0].proposal_boxes.tensor.tolist() == [[0.0, 0.0, 1.5, 2.0]]
    assert head_targets[0].gt_classes.tolist() == [0]


def test_forward_in_training_without_ground_truth():
    model = make_model()
    losses = model([{"image": image_a()}])
    assert len(losses) == 4
    assert model.proposal_generator.calls[0][2] is None
    assert model.roi_heads.calls[0][3] is None


def test_forward_in_training_with_precomputed_proposals():
    model = make_model(with_proposals=False, pixel_mean=[0.0], pixel_std=[1.0])
    assert model.proposal_generator is None
    with pytest.raises(AssertionError):
        model([{"image": torch.zeros(1, 2, 2)}])
    proposals = Instances((2, 2), proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, 1.0, 1.0]])))
    losses = model([{"image": torch.zeros(1, 2, 2), "proposals": proposals}])
    # only the losses of the heads: there is no proposal generator
    assert {k: float(v) for k, v in losses.items()} == {"loss_cls": 1.0, "loss_box_reg": 2.0}
    seen = model.roi_heads.calls[-1][2]
    assert len(seen) == 1
    assert seen[0].proposal_boxes.tensor.tolist() == [[0.0, 0.0, 1.0, 1.0]]


def test_forward_in_eval_postprocesses_to_requested_size():
    model = make_model()
    model.eval()
    outputs = model(
        [{"image": image_a(), "height": 4, "width": 12}, {"image": image_b()}],
    )
    assert isinstance(outputs, list)
    assert len(outputs) == 2
    assert [sorted(o) for o in outputs] == [["instances"], ["instances"]]
    first, second = outputs[0]["instances"], outputs[1]["instances"]
    # the 2x3 image is reported at 4x12: boxes are scaled by 4 in x and by 2 in y
    assert tuple(first.image_size) == (4, 12)
    assert first.pred_boxes.tensor.tolist() == [[0.0, 0.0, 6.0, 4.0]]
    assert first.scores.tolist() == [0.75]
    assert first.pred_classes.tolist() == [7]
    # without "height" and "width" the size of the input image is kept
    assert tuple(second.image_size) == (4, 2)
    assert second.pred_boxes.tensor.tolist() == [[0.0, 0.0, 1.0, 4.0]]
    assert model.proposal_generator.calls[0][2] is None
    assert model.roi_heads.calls[0][3] is None


def test_inference_without_postprocess_returns_raw_instances():
    model = make_model()
    model.eval()
    results = model.inference(
        [{"image": image_a(), "height": 4, "width": 12}], do_postprocess=False
    )
    assert len(results) == 1
    assert isinstance(results[0], Instances)
    assert tuple(results[0].image_size) == (2, 3)
    assert results[0].pred_boxes.tensor.tolist() == [[0.0, 0.0, 1.5, 2.0]]


def test_inference_with_detected_instances_skips_box_detection():
    model = make_model()
    model.eval()
    detected = [
        Instances(
            (2, 3),
            pred_boxes=Boxes(torch.tensor([[0.0, 0.0, 1.0, 1.0]])),
            pred_classes=torch.tensor([1]),
        )
    ]
    outputs = model.inference([{"image": image_a(), "height": 4, "width": 12}], detected)
    assert len(outputs) == 1
    out = outputs[0]["instances"]
    assert tuple(out.image_size) == (4, 12)
    assert out.pred_boxes.tensor.tolist() == [[0.0, 0.0, 4.0, 2.0]]
    assert out.pred_classes.tolist() == [1]
    # keypoints from the heads are rescaled as well: x by 4, y by 2
    assert out.pred_keypoints.tolist() == [[[4.0, 2.0, 1.0]]]
    assert model.proposal_generator.calls == []
    assert model.roi_heads.calls == []
    assert len(model.roi_heads.given) == 1
    assert model.roi_heads.given[0][0]["feat"].tolist() == [
        [[[1.625, 2.5, 3.375], [4.25, 5.125, 6.0]]]
    ]


def test_inference_with_precomputed_proposals():
    model = make_model(with_proposals=False)
    model.eval()
    proposals = Instances((2, 3), proposal_boxes=Boxes(torch.tensor([[1.0, 0.0, 3.0, 1.0]])))
    with pytest.raises(AssertionError):
        model.inference([{"image": image_a()}])
    outputs = model.inference([{"image": image_a(), "proposals": proposals}])
    assert outputs[0]["instances"].pred_boxes.tensor.tolist() == [[1.0, 0.0, 3.0, 1.0]]


def test_inference_refuses_training_mode_and_works_after_eval():
    model = make_model()
    with pytest.raises(AssertionError):
        model.inference([{"image": image_a()}])
    model.eval()
    assert len(model.inference([{"image": image_a()}])) == 1
    model.train()
    with pytest.raises(AssertionError):
        model.inference([{"image": image_a()}])
    assert isinstance(model([{"image": image_a()}]), dict)


def test_visualization_runs_every_vis_period_iterations():
    model = make_model(
        pixel_mean=[0.0, 0.0, 0.0], pixel_std=[1.0, 1.0, 1.0], input_format="BGR", vis_period=2
    )
    inputs = [
        {"image": torch.zeros(3, 16, 24), "instances": gt_instances()},
        {"image": torch.zeros(3, 16, 24), "instances": gt_instances()},
    ]
    with RecordingStorage() as storage:
        model(inputs)  # iteration 0
        assert len(storage.images) == 1
        storage.step()
        model(inputs)  # iteration 1
        assert len(storage.images) == 1
        storage.step()
        model(inputs)  # iteration 2
        assert len(storage.images) == 2
    name, img = storage.images[0]
    assert name == VIS_NAME
    # ground truth and proposals side by side, channels first
    assert isinstance(img, np.ndarray)
    assert img.shape == (3, 16, 48)
    assert img.dtype == np.uint8


def test_no_visualization_when_vis_period_is_zero():
    model = make_model(input_format="BGR")
    with RecordingStorage() as storage:
        model([{"image": torch.zeros(3, 16, 24), "instances": gt_instances()}])
    assert storage.images == []


def test_visualize_training_puts_one_image_per_batch():
    model = make_model(input_format="RGB")
    inputs = [
        {"image": torch.zeros(3, 16, 24), "instances": gt_instances()},
        {"image": torch.zeros(3, 8, 8), "instances": gt_instances(8, 8)},
    ]
    proposals = [
        Instances((16, 24), proposal_boxes=Boxes(torch.tensor([[2.0, 2.0, 9.0, 9.0]]))),
        Instances((8, 8), proposal_boxes=Boxes(torch.zeros(0, 4))),
    ]
    with RecordingStorage() as storage:
        assert model.visualize_training(inputs, proposals) is None
    assert [name for name, _ in storage.images] == [VIS_NAME]
    assert storage.images[0][1].shape == (3, 16, 48)


def test_visualize_training_needs_event_storage():
    model = make_model(input_format="RGB")
    inputs = [{"image": torch.zeros(3, 16, 24), "instances": gt_instances()}]
    proposals = [Instances((16, 24), proposal_boxes=Boxes(torch.zeros(0, 4)))]
    with pytest.raises(AssertionError, match="EventStorage"):
        model.visualize_training(inputs, proposals)


def test_from_config_gives_constructor_arguments():
    cfg = get_cfg()
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.PIXEL_MEAN = [10.0, 20.0, 30.0]
    cfg.MODEL.PIXEL_STD = [2.0, 3.0, 4.0]
    cfg.INPUT.FORMAT = "RGB"
    cfg.VIS_PERIOD = 5
    args = GeneralizedRCNN.from_config(cfg)
    assert sorted(args) == [
        "backbone",
        "input_format",
        "pixel_mean",
        "pixel_std",
        "proposal_generator",
        "roi_heads",
        "vis_period",
    ]
    assert isinstance(args["backbone"], Backbone)
    assert isinstance(args["proposal_generator"], nn.Module)
    assert isinstance(args["roi_heads"], nn.Module)
    assert args["input_format"] == "RGB"
    assert args["vis_period"] == 5
    assert list(args["pixel_mean"]) == [10.0, 20.0, 30.0]
    assert list(args["pixel_std"]) == [2.0, 3.0, 4.0]


def test_construction_from_config():
    cfg = get_cfg()
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.PIXEL_MEAN = [10.0, 20.0, 30.0]
    cfg.MODEL.PIXEL_STD = [2.0, 3.0, 4.0]
    model = GeneralizedRCNN(cfg)
    assert model.input_format == "BGR"
    assert model.vis_period == 0
    assert model.pixel_mean.flatten().tolist() == [10.0, 20.0, 30.0]
    assert model.pixel_std.flatten().tolist() == [2.0, 3.0, 4.0]
    images = model.preprocess_image([{"image": torch.full((3, 2, 2), 40.0)}])
    assert images.tensor[0, :, 0, 0].tolist() == pytest.approx([15.0, 20.0 / 3.0, 2.5])
    model.eval()
    with torch.no_grad():
        outputs = model([{"image": torch.zeros(3, 32, 48), "height": 64, "width": 96}])
    assert len(outputs) == 1
    instances = outputs[0]["instances"]
    assert tuple(instances.image_size) == (64, 96)
    assert sorted(instances.get_fields()) == ["pred_boxes", "pred_classes", "scores"]
    assert len(instances.pred_boxes) == len(instances.scores) == len(instances.pred_classes)
