import functools
import inspect
import logging
from fvcore.common.config import CfgNode as _CfgNode

from detectron2.utils.file_io import PathManager


class CfgNode(_CfgNode):
    """
    fvcore's CfgNode, except that yaml is loaded unsafely by default (never load a config
    from an untrusted source) and that configs are versioned: merging an old config file
    converts it.

    .. automethod:: clone
    .. automethod:: freeze
    .. automethod:: defrost
    .. automethod:: is_frozen
    .. automethod:: load_yaml_with_base
    .. automethod:: merge_from_list
    .. automethod:: merge_from_other_cfg
    """

    @classmethod
    def _open_cfg(cls, filename):
        return PathManager.open(filename, "r")

    def merge_from_file(self, cfg_filename: str, allow_unsafe: bool = True) -> None:
        assert PathManager.isfile(cfg_filename), f"Config file '{cfg_filename}' does not exist!"
        loaded_cfg = type(self)(self.load_yaml_with_base(cfg_filename, allow_unsafe=allow_unsafe))

        # Imported here because these modules import CfgNode.
        from .defaults import _C
        from .compat import downgrade_config, guess_version, upgrade_config

        assert (
            _C.VERSION == self.VERSION
        ), "CfgNode.merge_from_file is only allowed on a config object of latest version!"

        loaded_ver = loaded_cfg.get("VERSION", None)
        if loaded_ver is None:
            loaded_ver = guess_version(loaded_cfg, cfg_filename)
        assert loaded_ver <= self.VERSION, "Cannot merge a v{} config into a v{} config.".format(
            loaded_ver, self.VERSION
        )

        if loaded_ver == self.VERSION:
            self.merge_from_other_cfg(loaded_cfg)
            return
        logging.getLogger(__name__).warning(
            "Loading an old v{} config file '{}' by automatically upgrading to v{}. "
            "See docs/CHANGELOG.md for instructions to update your files.".format(
                loaded_ver, cfg_filename, self.VERSION
            )
        )
        # Merge into the full config of the old version, then upgrade the result.
        old_self = downgrade_config(self, to_version=loaded_ver)
        old_self.merge_from_other_cfg(loaded_cfg)
        new_config = upgrade_config(old_self)
        self.clear()
        self.update(new_config)

    def dump(self, *args, **kwargs):
        """
        Returns:
            str: a yaml string representation of the config
        """
        return super().dump(*args, **kwargs)


global_cfg = CfgNode()


def get_cfg() -> CfgNode:
    """Returns a copy of the default config."""
    from .defaults import _C

    return _C.clone()


def set_global_cfg(cfg: CfgNode) -> None:
    """Replaces the content of `global_cfg` with that of `cfg`."""
    global_cfg.clear()
    global_cfg.update(cfg)


def configurable(init_func=None, *, from_config=None):
    """
    Lets a callable be called with a config in place of its arguments.

    `@configurable` on `__init__`: the class needs a classmethod `from_config(cls, cfg, ...)`
    that returns the kwargs of `__init__`. `@configurable(from_config=f)` on a function:
    `f(cfg, ...)` returns its kwargs. The config is the first positional argument or the
    `cfg` keyword; extra keyword arguments that `from_config` does not take override the
    returned ones.
    """
    if init_func is not None:
        assert (
            inspect.isfunction(init_func)
            and from_config is None
            and init_func.__name__ == "__init__"
        ), "Incorrect use of @configurable. Check API documentation for examples."

        @functools.wraps(init_func)
        def wrapped(self, *args, **kwargs):
            message = "Class with @configurable must have a 'from_config' classmethod."
            try:
                from_config_func = type(self).from_config
            except AttributeError as e:
                raise AttributeError(message) from e
            if not inspect.ismethod(from_config_func):
                raise TypeError(message)

            if _called_with_cfg(*args, **kwargs):
                init_func(self, **_get_args_from_config(from_config_func, *args, **kwargs))
            else:
                init_func(self, *args, **kwargs)

        return wrapped

    if from_config is None:
        return configurable  # so that @configurable() equals @configurable
    assert inspect.isfunction(
        from_config
    ), "from_config argument of configurable must be a function!"

    def wrapper(orig_func):
        @functools.wraps(orig_func)
        def wrapped(*args, **kwargs):
            if _called_with_cfg(*args, **kwargs):
                return orig_func(**_get_args_from_config(from_config, *args, **kwargs))
            return orig_func(*args, **kwargs)

        wrapped.from_config = from_config
        return wrapped

    return wrapper


def _get_args_from_config(from_config_func, *args, **kwargs):
    params = inspect.signature(from_config_func).parameters
    if list(params)[0] != "cfg":
        if inspect.isfunction(from_config_func):
            name = from_config_func.__name__
        else:
            name = f"{from_config_func.__self__}.from_config"
        raise TypeError(f"{name} must take 'cfg' as the first argument!")
    if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params.values()):
        return from_config_func(*args, **kwargs)
    # Keyword arguments that from_config does not take go to the wrapped callable directly.
    extra_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k not in params}
    ret = from_config_func(*args, **kwargs)
    ret.update(extra_kwargs)
    return ret


def _called_with_cfg(*args, **kwargs):
    from omegaconf import DictConfig

    cfg_types = (_CfgNode, DictConfig)
    return bool(args and isinstance(args[0], cfg_types)) or isinstance(
        kwargs.get("cfg"), cfg_types
    )
