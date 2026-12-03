# Numerical behaviour of the DensePose HRNet backbone (densepose.modeling.hrnet).
import math
import pathlib
import sys

import pytest
import torch

try:
    import densepose  # noqa: F401
except ImportError:  # the DensePose project lives beside the main package in the repository
    for parent in pathlib.Path(__file__).resolve().parents:
        if (parent / "projects" / "DensePose" / "densepose").is_dir():
            sys.path.insert(0, str(parent / "projects" / "DensePose"))
            break

from densepose import add_densepose_config
from densepose.modeling.hrnet import PoseHigherResolutionNet, build_pose_hrnet_backbone
from detectron2.config import get_cfg
from detectron2.layers import ShapeSpec

FEATURES = ["p1", "p2", "p3", "p4"]


def tiny_cfg():
    """A four-branch HRNet with 2/4/8/16 channels and one block per branch."""
    cfg = get_cfg()
    add_densepose_config(cfg)
    hrnet = cfg.MODEL.HRNET
    for stage, branches in ((hrnet.STAGE2, 2), (hrnet.STAGE3, 3), (hrnet.STAGE4, 4)):
        stage.NUM_MODULES = 1
        stage.NUM_BRANCHES = branches
        stage.BLOCK = "BASIC"
        stage.NUM_BLOCKS = [1] * branches
        stage.NUM_CHANNELS = [2 * 2**i for i in range(branches)]
    return cfg


def fill(model):
    """Give every parameter a value that depends on its shape alone."""
    with torch.no_grad():
        for param in model.parameters():
            index = torch.arange(param.numel(), dtype=torch.float64)
            if param.dim() == 4:
                fan_in = param.shape[1] * param.shape[2] * param.shape[3]
                values = (0.15 + torch.cos(index * 0.7 + 0.3)) * (1.0 / math.sqrt(fan_in))
            else:
                values = 0.6 + 0.3 * torch.sin(index)
            param.copy_(values.reshape(param.shape))


def image(batch, height, width, phase=0.0):
    index = torch.arange(batch * 3 * height * width, dtype=torch.float64)
    return torch.sin(index * 0.37 + phase).reshape(batch, 3, height, width)


def filled_model():
    model = PoseHigherResolutionNet(tiny_cfg()).double()
    fill(model)
    return model


def sums(out):
    return {name: float(value.sum()) for name, value in out.items()}


EVAL_SUMS = {
    "p1": 891234.8316613468,
    "p2": 599510.4911712898,
    "p3": 689426.6788648991,
    "p4": 414766.13056576,
}
EVAL_CORNERS = {
    "p1": [3811.9086661080973, 2245.0281765056543],
    "p2": [2182.842844863936, 11692.013487421753],
    "p3": [10336.317856444899, 26481.7337585361],
    "p4": [1679.4641255513718, 33144.21675337224],
}
EVAL_MAX = {
    "p1": 13381.789404532161,
    "p2": 18948.88246858611,
    "p3": 33052.79002953691,
    "p4": 37089.068653953735,
}
ODD_SUMS = {"p1": 4224.2878482285005, "p2": 5246.1459896356855, "p3": 0.0, "p4": 47.47582709321941}
TRAIN_SUMS = {
    "p1": 2921.327028856954,
    "p2": 1448.5060220414275,
    "p3": 492.8276262689159,
    "p4": 205.95246777097077,
}
AFTER_SUMS = {
    "p1": 63513.116522325945,
    "p2": 36720.92775097125,
    "p3": 33807.14803892971,
    "p4": 20973.339387159256,
}


def test_eval_forward_values_with_fixed_weights():
    model = filled_model().eval()
    with torch.no_grad():
        out = model(image(1, 32, 48))
    assert list(out.keys()) == FEATURES
    assert {name: tuple(value.shape) for name, value in out.items()} == {
        "p1": (1, 2, 8, 12),
        "p2": (1, 4, 4, 6),
        "p3": (1, 8, 2, 3),
        "p4": (1, 16, 1, 2),
    }
    assert sums(out) == pytest.approx(EVAL_SUMS, rel=1e-6)
    for name in FEATURES:
        value = out[name]
        assert value.dtype == torch.float64
        corners = [float(value[0, 0, 0, 0]), float(value[0, -1, -1, -1])]
        assert corners == pytest.approx(EVAL_CORNERS[name], rel=1e-6)
        assert float(value.max()) == pytest.approx(EVAL_MAX[name], rel=1e-6)
        # every output map comes out of a ReLU
        assert float(value.min()) >= 0.0


def test_eval_forward_values_for_odd_input_size():
    model = filled_model().eval()
    with torch.no_grad():
        out = model(image(1, 9, 7))
    assert {name: tuple(value.shape) for name, value in out.items()} == {
        "p1": (1, 2, 3, 2),
        "p2": (1, 4, 2, 1),
        "p3": (1, 8, 1, 1),
        "p4": (1, 16, 1, 1),
    }
    assert sums(out) == pytest.approx(ODD_SUMS, rel=1e-6, abs=1e-9)


def test_eval_forward_repeats_and_keeps_input_and_statistics():
    model = filled_model().eval()
    x = image(1, 32, 48)
    kept = x.clone()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with torch.no_grad():
        first = model(x)
        second = model(x)
    assert torch.equal(x, kept)
    assert list(first.keys()) == list(second.keys()) == FEATURES
    for name in FEATURES:
        assert first[name].shape == second[name].shape
        assert torch.allclose(first[name], second[name], rtol=1e-9, atol=0.0)
    after = model.state_dict()
    assert list(after.keys()) == list(before.keys())
    for name, value in after.items():
        assert torch.equal(value, before[name]), name
    assert sums(second) == pytest.approx(EVAL_SUMS, rel=1e-6)


def test_eval_forward_treats_batch_items_independently():
    model = filled_model().eval()
    a = image(1, 16, 24)
    b = 3.0 * image(1, 16, 24, 2.0) + 1.0
    with torch.no_grad():
        both = model(torch.cat([a, b]))
        alone = [model(a), model(b)]
    assert list(both.keys()) == FEATURES
    # the two images are told apart, so the comparison below is not one of equal rows
    assert not torch.allclose(alone[0]["p1"], alone[1]["p1"], rtol=1e-3, atol=1e-3)
    for name in FEATURES:
        assert both[name].shape[0] == 2
        for i in range(2):
            assert both[name][i : i + 1].shape == alone[i][name].shape
            assert torch.allclose(both[name][i : i + 1], alone[i][name], rtol=1e-9, atol=1e-9)


def test_training_forward_uses_batch_statistics_and_updates_running_ones():
    model = filled_model()
    assert model.training is True
    counters = [k for k in model.state_dict() if k.endswith("num_batches_tracked")]
    assert len(counters) == 62
    assert all(int(model.state_dict()[k]) == 0 for k in counters)

    out = model(image(2, 32, 48, 1.0))
    assert {name: tuple(value.shape) for name, value in out.items()} == {
        "p1": (2, 2, 8, 12),
        "p2": (2, 4, 4, 6),
        "p3": (2, 8, 2, 3),
        "p4": (2, 16, 1, 2),
    }
    assert all(value.requires_grad for value in out.values())
    assert sums(out) == pytest.approx(TRAIN_SUMS, rel=1e-5)
    # one training step was seen by every normalization layer of the network
    assert all(int(model.state_dict()[k]) == 1 for k in counters)

    # the running statistics moved, so inference now gives other values than before training
    model.eval()
    with torch.no_grad():
        after = model(image(1, 32, 48))
    assert sums(after) == pytest.approx(AFTER_SUMS, rel=1e-5)
    assert all(int(model.state_dict()[k]) == 1 for k in counters)

    model.train()
    model(image(2, 32, 48, 1.0))
    assert all(int(model.state_dict()[k]) == 2 for k in counters)


def test_gradients_reach_the_input_from_every_output():
    model = filled_model().eval()
    for name in FEATURES:
        x = image(1, 16, 16).requires_grad_(True)
        out = model(x)
        out[name].sum().backward()
        assert x.grad is not None
        assert tuple(x.grad.shape) == (1, 3, 16, 16)
        assert float(x.grad.abs().sum()) > 0.0


def test_builder_gives_the_same_network_as_the_class():
    cfg = tiny_cfg()
    built = build_pose_hrnet_backbone(cfg, ShapeSpec(channels=3)).double().eval()
    assert isinstance(built, PoseHigherResolutionNet)
    fill(built)
    with torch.no_grad():
        out = built(image(1, 32, 48))
    assert sums(out) == pytest.approx(EVAL_SUMS, rel=1e-6)
