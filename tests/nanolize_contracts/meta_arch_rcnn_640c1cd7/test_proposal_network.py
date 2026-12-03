import logging
import pytest
import torch
from torch import nn

from detectron2.config import get_cfg
from detectron2.modeling import Backbone, ProposalNetwork
from detectron2.modeling.meta_arch import rcnn
from detectron2.structures import Boxes, Instances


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


MEAN = [1.0, 2.0, 3.0]
STD = [2.0, 4.0, 8.0]


def make_model(divisibility=0, constraints=None):
    return ProposalNetwork(
        backbone=TinyBackbone(divisibility, constraints),
        proposal_generator=TinyProposals(),
        pixel_mean=MEAN,
        pixel_std=STD,
    )


def image_a():
    return torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)


def image_b():
    return torch.full((3, 4, 2), 9.0)


def gt_instances():
    return Instances(
        (2, 3),
        gt_boxes=Boxes(torch.tensor([[0.0, 0.0, 2.0, 1.0]])),
        gt_classes=torch.tensor([4]),
    )


def test_constructor():
    model = make_model()
    assert isinstance(model, nn.Module)
    assert isinstance(model, rcnn.ProposalNetwork)
    assert model.training is True
    assert model.device == torch.device("cpu")
    assert tuple(model.pixel_mean.shape) == (3, 1, 1)
    assert model.pixel_mean.flatten().tolist() == MEAN
    assert model.pixel_std.flatten().tolist() == STD
    assert list(model.state_dict()) == []


def test_forward_in_training_returns_proposal_losses():
    model = make_model()
    losses = model([{"image": image_a(), "instances": gt_instances()}])
    assert {k: float(v) for k, v in losses.items()} == {"loss_rpn_cls": 0.25, "loss_rpn_loc": 0.5}
    # the backbone gets the normalized image and the generator the ground truth
    assert tuple(model.backbone.seen[0].shape) == (1, 3, 2, 3)
    assert model.backbone.seen[0][0].tolist() == [
        [[-0.5, 0.0, 0.5], [1.0, 1.5, 2.0]],
        [[1.0, 1.25, 1.5], [1.75, 2.0, 2.25]],
        [[1.125, 1.25, 1.375], [1.5, 1.625, 1.75]],
    ]
    images, features, gt_seen = model.proposal_generator.calls[0]
    assert [tuple(s) for s in images.image_sizes] == [(2, 3)]
    assert features["feat"].tolist() == [[[[1.625, 2.5, 3.375], [4.25, 5.125, 6.0]]]]
    assert len(gt_seen) == 1
    assert gt_seen[0].gt_boxes.tensor.tolist() == [[0.0, 0.0, 2.0, 1.0]]
    assert gt_seen[0].gt_classes.tolist() == [4]


def test_forward_without_ground_truth_passes_none():
    model = make_model()
    losses = model([{"image": image_a()}])
    assert sorted(losses) == ["loss_rpn_cls", "loss_rpn_loc"]
    assert model.proposal_generator.calls[0][2] is None


def test_forward_accepts_old_targets_key_with_warning(caplog):
    model = make_model()
    with caplog.at_level(logging.WARNING):
        losses = model([{"image": image_a(), "targets": gt_instances()}])
    assert sorted(losses) == ["loss_rpn_cls", "loss_rpn_loc"]
    gt_seen = model.proposal_generator.calls[0][2]
    assert len(gt_seen) == 1
    assert gt_seen[0].gt_classes.tolist() == [4]
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert "'targets' in the model inputs is now renamed to 'instances'!" in messages


def test_instances_key_wins_over_targets_key(caplog):
    model = make_model()
    other = Instances((2, 3), gt_boxes=Boxes(torch.zeros(0, 4)), gt_classes=torch.zeros(0))
    with caplog.at_level(logging.WARNING):
        model([{"image": image_a(), "instances": gt_instances(), "targets": other}])
    assert len(model.proposal_generator.calls[0][2][0]) == 1
    assert [r for r in caplog.records if "renamed" in r.getMessage()] == []


def test_forward_in_eval_returns_postprocessed_proposals():
    model = make_model()
    model.eval()
    outputs = model([{"image": image_a(), "height": 4, "width": 12}, {"image": image_b()}])
    assert isinstance(outputs, list)
    assert [sorted(o) for o in outputs] == [["proposals"], ["proposals"]]
    first, second = outputs[0]["proposals"], outputs[1]["proposals"]
    assert isinstance(first, Instances)
    # the 2x3 image is reported at 4x12: boxes are scaled by 4 in x and by 2 in y
    assert tuple(first.image_size) == (4, 12)
    assert first.proposal_boxes.tensor.tolist() == [[0.0, 0.0, 6.0, 4.0]]
    assert first.objectness_logits.tolist() == [2.5]
    # without "height" and "width" the size of the input image is kept
    assert tuple(second.image_size) == (4, 2)
    assert second.proposal_boxes.tensor.tolist() == [[0.0, 0.0, 1.0, 4.0]]
    assert second.objectness_logits.tolist() == [2.5]


def test_train_eval_train_sequence():
    model = make_model()
    inputs = [{"image": image_a()}]
    assert isinstance(model(inputs), dict)
    model.eval()
    assert isinstance(model(inputs), list)
    model.train()
    assert isinstance(model(inputs), dict)
    assert len(model.proposal_generator.calls) == 3


@pytest.mark.parametrize(
    "divisibility, constraints, expected_shape",
    [
        (0, None, (2, 3, 4, 3)),
        (4, None, (2, 3, 4, 4)),
        (0, {"square_size": 8}, (2, 3, 8, 8)),
        (4, {"size_divisibility": 5}, (2, 3, 5, 5)),
    ],
)
def test_batch_follows_backbone_padding(divisibility, constraints, expected_shape):
    model = make_model(divisibility, constraints)
    model.eval()
    outputs = model([{"image": image_a()}, {"image": image_b()}])
    batch = model.backbone.seen[0]
    assert tuple(batch.shape) == expected_shape
    # padding is zero and sits at the bottom and the right
    assert batch[0, 0, :2, :3].tolist() == [[-0.5, 0.0, 0.5], [1.0, 1.5, 2.0]]
    assert float(batch[0].sum()) == pytest.approx(22.875)
    assert float(batch[1].sum()) == pytest.approx(8 * (4.0 + 1.75 + 0.75))
    # padding does not change the reported image sizes
    assert [tuple(o["proposals"].image_size) for o in outputs] == [(2, 3), (4, 2)]


def test_from_config_gives_constructor_arguments():
    cfg = get_cfg()
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.PIXEL_MEAN = [10.0, 20.0, 30.0]
    cfg.MODEL.PIXEL_STD = [2.0, 3.0, 4.0]
    args = ProposalNetwork.from_config(cfg)
    assert sorted(args) == ["backbone", "pixel_mean", "pixel_std", "proposal_generator"]
    assert isinstance(args["backbone"], Backbone)
    assert isinstance(args["proposal_generator"], nn.Module)
    assert list(args["pixel_mean"]) == [10.0, 20.0, 30.0]
    assert list(args["pixel_std"]) == [2.0, 3.0, 4.0]


def test_construction_from_config():
    cfg = get_cfg()
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.PIXEL_MEAN = [10.0, 20.0, 30.0]
    cfg.MODEL.PIXEL_STD = [2.0, 3.0, 4.0]
    cfg.MODEL.RPN.POST_NMS_TOPK_TEST = 5
    model = ProposalNetwork(cfg)
    assert model.pixel_mean.flatten().tolist() == [10.0, 20.0, 30.0]
    assert model.pixel_std.flatten().tolist() == [2.0, 3.0, 4.0]
    model.eval()
    with torch.no_grad():
        outputs = model([{"image": torch.zeros(3, 32, 48), "height": 64, "width": 96}])
    assert len(outputs) == 1
    proposals = outputs[0]["proposals"]
    assert tuple(proposals.image_size) == (64, 96)
    assert sorted(proposals.get_fields()) == ["objectness_logits", "proposal_boxes"]
    assert len(proposals) <= 5
    assert len(proposals.proposal_boxes) == len(proposals.objectness_logits)
