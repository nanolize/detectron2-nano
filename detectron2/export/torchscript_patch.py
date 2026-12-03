import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from unittest import mock
import torch
from torch import nn

import detectron2  # noqa F401
from detectron2.structures.boxes import Boxes
from detectron2.structures.instances import Instances
from detectron2.utils.env import _import_file

_counter = 0


def _clear_jit_cache():
    from torch.jit._recursive import concrete_type_store
    from torch.jit._state import _jit_caching_layer

    concrete_type_store.type_store.clear()  # modules
    _jit_caching_layer.clear()  # free functions


def _add_instances_conversion_methods(newInstances):
    cls_name = newInstances.__name__

    @torch.jit.unused
    def from_instances(instances: Instances):
        ret = newInstances(instances.image_size)
        for name, val in instances.get_fields().items():
            assert hasattr(ret, f"_{name}"), f"No attribute named {name} in {cls_name}"
            setattr(ret, name, deepcopy(val))
        return ret

    newInstances.from_instances = from_instances


@contextmanager
def patch_instances(fields):
    """
    Inside this context TorchScript compiles Instances as a class with the statically
    typed attributes `fields` (dict of name -> type); that class is yielded.
    """
    with tempfile.TemporaryDirectory(prefix="detectron2") as tmp_dir:
        # TorchScript reads the source of the class, so it has to be in a file.
        cls_name, source = _gen_instance_module(fields)
        path = os.path.join(tmp_dir, cls_name + ".py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(source)
        # Nothing compiled with another Instances class may be reused.
        _clear_jit_cache()
        module = _import(path)
        try:
            new_instances = getattr(module, cls_name)
            torch.jit.script(new_instances)
            # TorchScript now takes Instances for compiled, as the new class
            Instances.__torch_script_class__ = True
            Instances._jit_override_qualname = torch._jit_internal._qualified_name(new_instances)

            _add_instances_conversion_methods(new_instances)
            yield new_instances
        finally:
            try:
                del Instances.__torch_script_class__
                del Instances._jit_override_qualname
            except AttributeError:
                pass
            sys.modules.pop(module.__name__)


def _gen_instance_class(fields):
    """fields: dict of name -> type. Returns the name and the source of the scripted class."""
    global _counter
    _counter += 1
    cls_name = "ScriptedInstances{}".format(_counter)

    for name in fields:
        assert isinstance(name, str), f"Field name must be str, got {name}"
    types = {name: f"{t.__module__}.{t.__name__}" for name, t in fields.items()}
    empty = cls_name + "(self.image_size" + ", None" * len(fields) + ")"

    def per_field(template, names=fields):
        return "".join(template.format(n=n, T=types[n]) for n in names)

    def copying_method(signature, statement, names=fields):
        """A method that returns a new object with `statement` run for every set field."""
        body = per_field(
            "        v = self._{n}\n        if v is not None:\n" + statement + "\n", names
        )
        head = f'    def {signature} -> "{cls_name}":\n        ret = {empty}\n'
        return head + body + "        return ret\n\n"

    def field_value(name):
        if fields[name] == Boxes:
            return "v.tensor"
        if fields[name] == torch.Tensor:
            return "v"
        return f'assert False, "unsupported type {str(fields[name])}"'

    source = (
        f"class {cls_name}:\n"
        "    def __init__(self, image_size: Tuple[int, int]"
        + per_field(", {n}: Optional[{T}] = None")
        + "):\n"
        "        self.image_size = image_size\n"
        f"        self._field_names = {tuple(fields)}\n"
        + per_field("        self._{n} = torch.jit.annotate(Optional[{T}], {n})\n")
        + "\n"
        # the getter refines the Optional type through a local, as TorchScript requires
        + per_field(
            "    @property\n"
            "    def {n}(self) -> {T}:\n"
            "        v = self._{n}\n"
            '        assert v is not None, "{n} is None and cannot be accessed!"\n'
            "        return v\n\n"
            "    @{n}.setter\n"
            "    def {n}(self, value: {T}) -> None:\n"
            "        self._{n} = value\n\n"
        )
        + "    def __len__(self) -> int:\n"
        + per_field(
            "        v = self._{n}\n        if v is not None:\n            return len(v)\n"
        )
        + '        raise NotImplementedError("Empty Instances does not support __len__!")\n\n'
        "    def has(self, name: str) -> bool:\n"
        + per_field('        if name == "{n}":\n            return self._{n} is not None\n')
        + "        return False\n\n"
        # fields without a `to` method are left out of the result
        + copying_method(
            "to(self, device: torch.device)",
            "            ret._{n} = v.to(device)",
            [n for n, t in fields.items() if hasattr(t, "to")],
        )
        + copying_method("__getitem__(self, item)", "            ret._{n} = v[item]")
        # unlike Instances.cat, this does not check that sizes and fields agree
        + copying_method(
            f'cat(self, instances: List["{cls_name}"])',
            "            values: List[{T}] = [x.{n} for x in instances]\n"
            "            if torch.jit.isinstance(v, torch.Tensor):\n"
            "                ret._{n} = torch.cat(values, dim=0)\n"
            "            else:\n"
            "                ret._{n} = v.cat(values)",
        )
        + "    def get_fields(self) -> Dict[str, Tensor]:\n"
        "        ret = {}\n"
        + "".join(
            f"        v = self._{n}\n        if v is not None:\n"
            f'            ret["{n}"] = {field_value(n)}\n'
            for n in fields
        )
        + "        return ret\n"
    )
    return cls_name, source


def _gen_instance_module(fields):
    cls_name, cls_def = _gen_instance_class(fields)
    header = (
        "import torch\n"
        "from torch import Tensor\n"
        "from typing import *\n\n"
        "import detectron2\n"
        "from detectron2.structures import Boxes, Instances\n\n\n"
    )
    return cls_name, header + cls_def


def _import(path):
    return _import_file(
        "{}{}".format(sys.modules[__name__].__name__, _counter), path, make_importable=True
    )


@contextmanager
def patch_builtin_len(modules=()):
    """
    Inside this context len() in the ROI head modules, and in the modules named in
    `modules`, calls __len__ directly: unlike len() it may return a tensor, which keeps
    sizes symbolic while tracing.
    """

    def _new_len(obj):
        return obj.__len__()

    names = [
        "detectron2.modeling.roi_heads.fast_rcnn",
        "detectron2.modeling.roi_heads.mask_head",
        "detectron2.modeling.roi_heads.keypoint_head",
    ] + list(modules)
    with ExitStack() as stack:
        for name in names:
            stack.enter_context(mock.patch(name + ".len")).side_effect = _new_len
        yield


def patch_nonscriptable_classes():
    from detectron2.modeling.backbone.fpn import FPN
    from detectron2.modeling.backbone.resnet import ResNet
    from detectron2.modeling.roi_heads.roi_heads import StandardROIHeads

    # TorchScript needs the submodules these backbones loop over in a ModuleList
    # (pytorch issue 36061). The copies have other parameter names in their state_dict.

    def prepare_resnet(self):
        ret = deepcopy(self)
        ret.stages = nn.ModuleList(ret.stages)
        for name in self.stage_names:
            delattr(ret, name)
        return ret

    ResNet.__prepare_scriptable__ = prepare_resnet

    def prepare_fpn(self):
        ret = deepcopy(self)
        ret.lateral_convs = nn.ModuleList(ret.lateral_convs)
        ret.output_convs = nn.ModuleList(ret.output_convs)
        for name, _ in self.named_children():
            if name.startswith("fpn_"):
                delattr(ret, name)
        return ret

    FPN.__prepare_scriptable__ = prepare_fpn

    # Constants for the compiler, which then drops the code of the heads a model lacks.
    if hasattr(StandardROIHeads, "__annotations__"):
        # a copy, not to change the annotations of a base class
        StandardROIHeads.__annotations__ = deepcopy(StandardROIHeads.__annotations__)
        StandardROIHeads.__annotations__["mask_on"] = torch.jit.Final[bool]
        StandardROIHeads.__annotations__["keypoint_on"] = torch.jit.Final[bool]


patch_nonscriptable_classes()


@contextmanager
def freeze_training_mode(model):
    """
    Inside this context `training` is a constant of every submodule's class, so that
    TorchScript compiles only the code of the mode each module is in.
    """
    # __constants__, the old way to declare constants, cannot be mixed with annotations
    classes = {type(m) for m in model.modules() if not hasattr(type(m), "__constants__")}
    for cls in classes:
        cls.__annotations__["training"] = torch.jit.Final[bool]
    yield
    for cls in classes:
        cls.__annotations__["training"] = bool
