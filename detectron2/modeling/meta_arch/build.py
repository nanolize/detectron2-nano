import torch

from detectron2.utils.logger import _log_api_usage
from detectron2.utils.registry import Registry

# Entries are called as obj(cfg) and return an nn.Module.
META_ARCH_REGISTRY = Registry("META_ARCH")


def build_model(cfg):
    """Builds cfg.MODEL.META_ARCHITECTURE on cfg.MODEL.DEVICE; loads no weights."""
    name = cfg.MODEL.META_ARCHITECTURE
    model = META_ARCH_REGISTRY.get(name)(cfg)
    model.to(torch.device(cfg.MODEL.DEVICE))
    _log_api_usage("modeling.meta_arch." + name)
    return model
