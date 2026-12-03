import collections.abc as abc
import dataclasses
import logging
from typing import Any

from detectron2.utils.registry import _convert_target_to_string, locate

__all__ = ["dump_dataclass", "instantiate"]


def dump_dataclass(obj: Any):
    """Turns a dataclass instance into a dict that `instantiate` can rebuild."""
    assert dataclasses.is_dataclass(obj) and not isinstance(
        obj, type
    ), "dump_dataclass() requires an instance of a dataclass."

    def dump(v):
        return dump_dataclass(v) if dataclasses.is_dataclass(v) else v

    ret = {"_target_": _convert_target_to_string(type(obj))}
    for f in dataclasses.fields(obj):
        v = dump(getattr(obj, f.name))
        if isinstance(v, (list, tuple)):
            v = [dump(x) for x in v]
        ret[f.name] = v
    return ret


def instantiate(cfg):
    """
    Recursively builds what mappings with a "_target_" key describe: the target (a callable
    or its dotted name) called with the other keys. Lists are handled element-wise.
    """
    from omegaconf import ListConfig, DictConfig, OmegaConf

    if isinstance(cfg, ListConfig):
        return ListConfig([instantiate(x) for x in cfg], flags={"allow_objects": True})
    if isinstance(cfg, list):
        return [instantiate(x) for x in cfg]

    # A structured config (backed by a dataclass) becomes the dataclass instance.
    if isinstance(cfg, DictConfig) and dataclasses.is_dataclass(cfg._metadata.object_type):
        return OmegaConf.to_object(cfg)

    if not (isinstance(cfg, abc.Mapping) and "_target_" in cfg):
        return cfg

    kwargs = {k: instantiate(v) for k, v in cfg.items()}
    target = instantiate(kwargs.pop("_target_"))
    if isinstance(target, str):
        target_name = target
        target = locate(target_name)
        assert target is not None, target_name
    else:
        try:
            target_name = target.__module__ + "." + target.__qualname__
        except Exception:
            target_name = str(target)
    assert callable(target), f"_target_ {target} does not define a callable object"
    try:
        return target(**kwargs)
    except TypeError:
        logging.getLogger(__name__).error(f"Error when instantiating {target_name}!")
        raise
