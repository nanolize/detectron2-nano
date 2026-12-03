from typing import Any
import pydoc
from fvcore.common.registry import Registry

__all__ = ["Registry", "locate"]


def _convert_target_to_string(t: Any) -> str:
    """Inverse of locate(): the shortest "package.qualname" path that still resolves to `t`."""
    module, qualname = t.__module__, t.__qualname__
    parts = module.split(".")
    for k in range(1, len(parts)):
        candidate = ".".join(parts[:k]) + "." + qualname
        try:
            if locate(candidate) is t:
                return candidate
        except ImportError:
            pass
    return f"{module}.{qualname}"


def locate(name: str) -> Any:
    obj = pydoc.locate(name)
    if obj is None:
        # pydoc fails on names such as torch.optim.sgd.SGD; hydra's locator handles them.
        try:
            from hydra.utils import _locate
        except ImportError as e:
            raise ImportError(f"Cannot dynamically locate object {name}!") from e
        obj = _locate(name)
    return obj
