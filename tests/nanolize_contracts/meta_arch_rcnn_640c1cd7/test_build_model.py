import pytest
import torch
from torch import nn

from detectron2.config import get_cfg
from detectron2.modeling import (
    META_ARCH_REGISTRY,
    GeneralizedRCNN,
    ProposalNetwork,
    build_model,
    meta_arch,
)


def cpu_cfg():
    cfg = get_cfg()
    cfg.MODEL.DEVICE = "cpu"
    return cfg


class NanolizeRecorderArch(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg_name = cfg.MODEL.META_ARCHITECTURE
        self.weight = nn.Parameter(torch.zeros(2))


def register_recorder():
    # registering a name twice is an error, so do it once per process
    if "NanolizeRecorderArch" not in META_ARCH_REGISTRY:
        META_ARCH_REGISTRY.register(NanolizeRecorderArch)


def test_default_config_builds_generalized_rcnn():
    cfg = cpu_cfg()
    assert cfg.MODEL.META_ARCHITECTURE == "GeneralizedRCNN"
    model = build_model(cfg)
    assert isinstance(model, GeneralizedRCNN)
    assert model.training is True
    assert model.device == torch.device("cpu")
    assert model.input_format == "BGR"
    assert model.vis_period == 0
    assert model.pixel_mean.flatten().tolist() == pytest.approx([103.53, 116.28, 123.675])
    assert model.pixel_std.flatten().tolist() == [1.0, 1.0, 1.0]
    assert model.proposal_generator is not None
    assert all(p.device == torch.device("cpu") for p in model.parameters())


def test_meta_architecture_selects_the_class():
    cfg = cpu_cfg()
    cfg.MODEL.META_ARCHITECTURE = "ProposalNetwork"
    model = meta_arch.build_model(cfg)
    assert isinstance(model, ProposalNetwork)
    assert not isinstance(model, GeneralizedRCNN)
    assert model.device == torch.device("cpu")


def test_built_model_runs_inference():
    cfg = cpu_cfg()
    model = build_model(cfg)
    model.eval()
    with torch.no_grad():
        outputs = model([{"image": torch.zeros(3, 32, 48), "height": 16, "width": 24}])
    assert len(outputs) == 1
    assert sorted(outputs[0]) == ["instances"]
    assert tuple(outputs[0]["instances"].image_size) == (16, 24)


def test_unknown_meta_architecture():
    cfg = cpu_cfg()
    cfg.MODEL.META_ARCHITECTURE = "NoSuchArch"
    with pytest.raises(KeyError, match="NoSuchArch"):
        build_model(cfg)


def test_registered_architecture_is_called_with_cfg():
    register_recorder()
    cfg = cpu_cfg()
    cfg.MODEL.META_ARCHITECTURE = "NanolizeRecorderArch"
    model = build_model(cfg)
    assert isinstance(model, NanolizeRecorderArch)
    assert model.cfg_name == "NanolizeRecorderArch"
    assert model.weight.device == torch.device("cpu")
    # every call builds a new model
    again = build_model(cfg)
    assert isinstance(again, NanolizeRecorderArch)
    assert again.cfg_name == "NanolizeRecorderArch"


def test_registry_holds_the_rcnn_architectures():
    assert META_ARCH_REGISTRY.get("GeneralizedRCNN") == GeneralizedRCNN
    assert META_ARCH_REGISTRY.get("ProposalNetwork") == ProposalNetwork
    assert "GeneralizedRCNN" in META_ARCH_REGISTRY
    assert "ProposalNetwork" in META_ARCH_REGISTRY
    assert "NoSuchArch" not in META_ARCH_REGISTRY
    assert meta_arch.META_ARCH_REGISTRY.get("GeneralizedRCNN") == meta_arch.GeneralizedRCNN
    with pytest.raises(KeyError, match="No object named 'NoSuchArch' found in 'META_ARCH'"):
        META_ARCH_REGISTRY.get("NoSuchArch")
    # an object of the registry builds the model when called with a config
    model = META_ARCH_REGISTRY.get("ProposalNetwork")(cpu_cfg())
    assert isinstance(model, ProposalNetwork)
    assert model.device == torch.device("cpu")
