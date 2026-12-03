import ast
import builtins
import collections.abc as abc
import importlib
import inspect
import logging
import os
import uuid
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import is_dataclass
from typing import List, Tuple, Union
import cloudpickle
import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf, SCMode

from detectron2.utils.file_io import PathManager
from detectron2.utils.registry import _convert_target_to_string

__all__ = ["LazyCall", "LazyConfig"]

_ALLOW_OBJECTS = {"allow_objects": True}


class LazyCall:
    """
    Wraps a callable: calling the wrapper (with keyword arguments only) returns a DictConfig
    that describes the call, for `instantiate` to execute.
    """

    def __init__(self, target):
        if not (callable(target) or isinstance(target, (str, abc.Mapping))):
            raise TypeError(
                f"target of LazyCall must be a callable or defines a callable! Got {target}"
            )
        self._target = target

    def __call__(self, **kwargs):
        target = self._target
        if is_dataclass(target):
            # omegaconf cannot hold a dataclass type.
            target = _convert_target_to_string(target)
        kwargs["_target_"] = target
        return DictConfig(content=kwargs, flags=_ALLOW_OBJECTS)


def _visit_dict_config(cfg, func):
    if isinstance(cfg, DictConfig):
        func(cfg)
        cfg = cfg.values()
    elif not isinstance(cfg, ListConfig):
        return
    for v in cfg:
        _visit_dict_config(v, func)


def _read(filename):
    with PathManager.open(filename) as f:
        return f.read()


def _validate_py_syntax(filename):
    try:
        ast.parse(_read(filename))
    except SyntaxError as e:
        raise SyntaxError(f"Config file {filename} has syntax error!") from e


def _cast_to_config(obj):
    if isinstance(obj, dict):
        return DictConfig(obj, flags=_ALLOW_OBJECTS)
    return obj


# Namespace of the modules that config files are loaded as.
_CFG_PACKAGE_NAME = "detectron2._cfg_loader"


def _random_package_name(filename):
    return _CFG_PACKAGE_NAME + str(uuid.uuid4())[:4] + "." + os.path.basename(filename)


def _exec_config(filename, namespace):
    _validate_py_syntax(filename)
    # Compiling with the file name puts it into tracebacks and lets load_rel find it.
    exec(compile(_read(filename), filename, "exec"), namespace)


def _find_relative_file(original_file, relative_import_path, level):
    # "from . import x" is refused: it is unclear whether x would be a module or a config.
    relative_import_err = (
        " Relative import of directories is not allowed within config files. "
        "Within a config file, relative import can only import other config files. "
    )
    if not relative_import_path:
        raise ImportError(relative_import_err)

    cur_file = os.path.dirname(original_file)
    for _ in range(level - 1):
        cur_file = os.path.dirname(cur_file)
    cur_file = os.path.join(cur_file, *relative_import_path.lstrip(".").split("."))
    if not cur_file.endswith(".py"):
        cur_file += ".py"
    if not PathManager.isfile(cur_file):
        cur_file_no_suffix = cur_file[: -len(".py")]
        if PathManager.isdir(cur_file_no_suffix):
            raise ImportError(f"Cannot import from {cur_file_no_suffix}." + relative_import_err)
        raise ImportError(
            f"Cannot import name {relative_import_path} from "
            f"{original_file}: {cur_file} does not exist."
        )
    return cur_file


@contextmanager
def _patch_import():
    """
    Makes relative imports inside config files locate files by path alone (no packages
    needed, any PathManager storage), skip sys.modules, and turn imported dicts into DictConfig.
    """
    old_import = builtins.__import__

    def new_import(name, globals=None, locals=None, fromlist=(), level=0):
        if (
            level != 0
            and globals is not None
            and (globals.get("__package__", "") or "").startswith(_CFG_PACKAGE_NAME)
        ):
            cur_file = _find_relative_file(globals["__file__"], name, level)
            spec = importlib.machinery.ModuleSpec(
                _random_package_name(cur_file), None, origin=cur_file
            )
            module = importlib.util.module_from_spec(spec)
            module.__file__ = cur_file
            _exec_config(cur_file, module.__dict__)
            for name in fromlist:
                module.__dict__[name] = _cast_to_config(module.__dict__[name])
            return module
        return old_import(name, globals, locals, fromlist=fromlist, level=level)

    builtins.__import__ = new_import
    try:
        yield new_import
    finally:
        builtins.__import__ = old_import


def _to_py_str(obj, prefix=(), inside_call=False):
    if isinstance(obj, abc.Mapping) and "_target_" in obj:
        target = _convert_target_to_string(obj.pop("_target_"))
        args = ", ".join(f"{k}={_to_py_str(v, inside_call=True)}" for k, v in sorted(obj.items()))
        return "".join(prefix) + f"{target}({args})"
    if isinstance(obj, abc.Mapping) and not inside_call:
        # Top-level configs: one assignment per line, with dot-separated prefixes.
        lines = []
        for k, v in sorted(obj.items()):
            if isinstance(v, abc.Mapping) and "_target_" not in v:
                lines.append(_to_py_str(v, prefix=(*prefix, k + ".")))
            else:
                lines.append("".join(prefix) + f"{k}={_to_py_str(v)}")
        return "\n".join(lines)
    if isinstance(obj, abc.Mapping):
        items = (f"{repr(k)}: {_to_py_str(v, inside_call=True)}" for k, v in sorted(obj.items()))
        return "{" + ",".join(items) + "}"
    if isinstance(obj, list):
        return "[" + ",".join(_to_py_str(x, inside_call=inside_call) for x in obj) + "]"
    return repr(obj)


class LazyConfig:

    @staticmethod
    def load_rel(filename: str, keys: Union[None, str, Tuple[str, ...]] = None):
        """Like load(), with `filename` relative to the source file of the caller."""
        caller_fname = inspect.stack()[1][0].f_code.co_filename
        assert caller_fname != "<string>", "load_rel Unable to find caller"
        return LazyConfig.load(os.path.join(os.path.dirname(caller_fname), filename), keys)

    @staticmethod
    def load(filename: str, keys: Union[None, str, Tuple[str, ...]] = None):
        """
        Loads a .py or .yaml config. With `keys` (a name or a tuple of names), returns their
        value(s); without, a config of all the config objects of the file.
        """
        filename = filename.replace("/./", "/")
        if os.path.splitext(filename)[1] not in [".py", ".yaml", ".yml"]:
            raise ValueError(f"Config file {filename} has to be a python or yaml file.")
        is_py = filename.endswith(".py")
        if is_py:
            ret = {"__file__": filename, "__package__": _random_package_name(filename)}
            with _patch_import():
                _exec_config(filename, ret)
        else:
            with PathManager.open(filename) as f:
                obj = yaml.unsafe_load(f)
            ret = OmegaConf.create(obj, flags=_ALLOW_OBJECTS)

        if keys is not None:
            if isinstance(keys, str):
                return _cast_to_config(ret[keys])
            return tuple(_cast_to_config(ret[a]) for a in keys)
        if is_py:
            ret = DictConfig(
                {
                    name: _cast_to_config(value)
                    for name, value in ret.items()
                    if isinstance(value, (DictConfig, ListConfig, dict))
                    and not name.startswith("_")
                },
                flags=_ALLOW_OBJECTS,
            )
        return ret

    @staticmethod
    def save(cfg, filename: str):
        """
        Saves the config as yaml. If it holds objects that yaml cannot represent or load back
        (e.g. a lambda), it is also pickled with cloudpickle to `filename + ".pkl"`.
        """
        logger = logging.getLogger(__name__)
        try:
            cfg = deepcopy(cfg)
        except Exception:
            pass
        else:
            # On the copy, targets are written as dotted names, for a nicer yaml.
            def _replace_type_by_name(x):
                if "_target_" in x and callable(x._target_):
                    try:
                        x._target_ = _convert_target_to_string(x._target_)
                    except AttributeError:
                        pass

            _visit_dict_config(cfg, _replace_type_by_name)

        save_pkl = False
        try:
            # Interpolations stay unresolved; dataclasses keep their type for instantiation.
            container = OmegaConf.to_container(
                cfg, resolve=False, structured_config_mode=SCMode.INSTANTIATE
            )
            dumped = yaml.dump(container, default_flow_style=None, allow_unicode=True, width=9999)
            with PathManager.open(filename, "w") as f:
                f.write(dumped)

            try:
                yaml.unsafe_load(dumped)
            except Exception:
                logger.warning(
                    "The config contains objects that cannot serialize to a valid yaml. "
                    f"{filename} is human-readable but cannot be loaded."
                )
                save_pkl = True
        except Exception:
            logger.exception("Unable to serialize the config to yaml. Error:")
            save_pkl = True

        if save_pkl:
            new_filename = filename + ".pkl"
            try:
                with PathManager.open(new_filename, "wb") as f:
                    cloudpickle.dump(cfg, f)
                logger.warning(f"Config is saved using cloudpickle at {new_filename}.")
            except Exception:
                pass

    @staticmethod
    def apply_overrides(cfg, overrides: List[str]):
        """Applies "key=value" overrides (hydra's grammar if hydra is installed) in place."""

        def safe_update(key, value):
            parts = key.split(".")
            for idx in range(1, len(parts)):
                prefix = ".".join(parts[:idx])
                v = OmegaConf.select(cfg, prefix, default=None)
                if v is None:
                    break
                if not OmegaConf.is_config(v):
                    raise KeyError(
                        f"Trying to update key {key}, but {prefix} "
                        f"is not a config, but has type {type(v)}."
                    )
            OmegaConf.update(cfg, key, value, merge=True)

        try:
            from hydra.core.override_parser.overrides_parser import OverridesParser
        except ImportError:
            # Fallback without hydra's features and error checking.
            for o in overrides:
                key, value = o.split("=")
                try:
                    value = ast.literal_eval(value)
                except NameError:
                    pass
                safe_update(key, value)
        else:
            for o in OverridesParser.create().parse_overrides(overrides):
                value = o.value()
                if o.is_delete():
                    raise NotImplementedError("deletion is not yet a supported override")
                safe_update(o.key_or_group, value)
        return cfg

    @staticmethod
    def to_py(cfg, prefix: str = "cfg."):
        """Renders the config as Python-like pseudo code rooted at `prefix`, to be read, not run."""
        import black

        py_str = _to_py_str(OmegaConf.to_container(cfg, resolve=True), prefix=(prefix,))
        try:
            return black.format_str(py_str, mode=black.Mode())
        except black.InvalidInput:
            return py_str
