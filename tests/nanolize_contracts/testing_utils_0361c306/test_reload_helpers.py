import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from detectron2.config import LazyCall, instantiate
from detectron2.layers import ShapeSpec
from detectron2.utils.testing import reload_lazy_config, reload_script_model


def scripted_linear() -> torch.jit.ScriptModule:
    linear = torch.nn.Linear(2, 1)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[2.0, 3.0]]))
        linear.bias.copy_(torch.tensor([0.5]))
    return torch.jit.script(linear)


def test_reload_script_model_keeps_behavior_and_state() -> None:
    scripted = scripted_linear()
    reloaded = reload_script_model(scripted)
    assert isinstance(reloaded, torch.jit.ScriptModule)
    x = torch.tensor([[1.0, 1.0], [2.0, -1.0]])
    assert reloaded(x).tolist() == [[5.5], [1.5]]
    assert torch.equal(reloaded(x), scripted(x))
    state = reloaded.state_dict()
    assert sorted(state.keys()) == ["bias", "weight"]
    assert state["weight"].tolist() == [[2.0, 3.0]]
    assert state["bias"].tolist() == [0.5]


def test_reload_script_model_returns_independent_copy() -> None:
    scripted = scripted_linear()
    reloaded = reload_script_model(scripted)
    with torch.no_grad():
        reloaded.bias.add_(10.0)
    x = torch.tensor([[1.0, 1.0]])
    # the copy changed, the module it was made from did not
    assert reloaded(x).tolist() == [[15.5]]
    assert scripted(x).tolist() == [[5.5]]


def test_reload_script_model_twice() -> None:
    scripted = scripted_linear()
    once = reload_script_model(scripted)
    twice = reload_script_model(once)
    assert isinstance(twice, torch.jit.ScriptModule)
    x = torch.tensor([[0.0, 0.0], [1.0, 2.0]])
    assert twice(x).tolist() == [[0.5], [8.5]]
    assert torch.equal(twice(x), once(x))


def test_reload_script_model_traced_module_without_parameters() -> None:
    traced = torch.jit.trace(torch.nn.ReLU(), torch.zeros(3))
    reloaded = reload_script_model(traced)
    assert isinstance(reloaded, torch.jit.ScriptModule)
    assert reloaded(torch.tensor([-1.0, 0.0, 2.0])).tolist() == [0.0, 0.0, 2.0]
    assert list(reloaded.state_dict().keys()) == []


def test_reload_script_model_scripted_function() -> None:
    @torch.jit.script
    def add_one(x: Tensor):
        return x + 1

    reloaded = reload_script_model(add_one)
    assert reloaded(torch.tensor([1.0, 2.0])).tolist() == [2.0, 3.0]


def test_reload_lazy_config_lazy_call_still_instantiates() -> None:
    cfg = LazyCall(ShapeSpec)(channels=3, stride=2)
    reloaded = reload_lazy_config(cfg)
    assert isinstance(reloaded, DictConfig)
    assert reloaded.channels == 3
    assert reloaded.stride == 2
    assert sorted(reloaded.keys()) == ["_target_", "channels", "stride"]
    assert instantiate(reloaded) == ShapeSpec(channels=3, stride=2)
    assert instantiate(reloaded) == instantiate(cfg)


def test_reload_lazy_config_nested_lazy_calls() -> None:
    cfg = OmegaConf.create(
        {
            "shape": LazyCall(ShapeSpec)(channels=5, height=7),
            "sizes": [1, 2, 3],
            "name": "net",
            "ratio": 0.5,
            "flag": True,
            "nothing": None,
        },
        flags={"allow_objects": True},
    )
    reloaded = reload_lazy_config(cfg)
    assert isinstance(reloaded, DictConfig)
    assert sorted(reloaded.keys()) == ["flag", "name", "nothing", "ratio", "shape", "sizes"]
    assert list(reloaded.sizes) == [1, 2, 3]
    assert reloaded.name == "net"
    assert reloaded.ratio == 0.5
    assert reloaded.flag is True
    assert reloaded.nothing is None
    assert instantiate(reloaded.shape) == ShapeSpec(channels=5, height=7)


def test_reload_lazy_config_plain_values_round_trip() -> None:
    content = {"a": 1, "b": [1, 2], "c": {"d": "x"}}
    reloaded = reload_lazy_config(OmegaConf.create(content))
    assert isinstance(reloaded, DictConfig)
    assert OmegaConf.to_container(reloaded) == content


def test_reload_lazy_config_empty_config() -> None:
    reloaded = reload_lazy_config(OmegaConf.create({}))
    assert isinstance(reloaded, DictConfig)
    assert OmegaConf.to_container(reloaded) == {}
