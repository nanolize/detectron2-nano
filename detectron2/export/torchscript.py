import os
import torch

from detectron2.utils.file_io import PathManager

from .torchscript_patch import freeze_training_mode, patch_instances

__all__ = ["scripting_with_instances", "dump_torchscript_IR"]


def scripting_with_instances(model, fields):
    """
    torch.jit.script for a model in evaluation mode that uses Instances.
    fields: dict of name -> type of every attribute an Instances has anywhere in the model.
    """
    assert (
        not model.training
    ), "Currently we only support exporting models in evaluation mode to torchscript"

    with freeze_training_mode(model), patch_instances(fields):
        return torch.jit.script(model)


# the old name
export_torchscript_with_instances = scripting_with_instances


def _script_module(mod):
    if isinstance(mod, torch.jit.TracedModule):
        return mod._actual_script_module
    return mod


def _code(mod):
    # the private attribute has more than `mod.code`
    try:
        return _script_module(mod)._c.code
    except AttributeError:
        pass
    try:
        return mod.code
    except AttributeError:
        return None


def dump_torchscript_IR(model, dir):
    dir = os.path.expanduser(dir)
    PathManager.mkdirs(dir)
    is_function = isinstance(model, torch.jit.ScriptFunction)

    def write(name, text):
        with PathManager.open(os.path.join(dir, name), "w") as f:
            f.write(text)

    def module_code(prefix, mod):
        code = _code(mod)
        name = prefix or "root model"
        if code is None:
            text = f"Could not found code for {name} (type={mod.original_name})\n\n"
        else:
            text = f"\nCode for {name}, type={mod.original_name}:\n{code}\n" + "-" * 80
        return text + "".join(
            module_code(prefix + "." + child_name, child)
            for child_name, child in mod.named_children()
        )

    write("model_ts_code.txt", _code(model) if is_function else module_code("", model))

    try:
        # with the graphs of all submodules
        graph = _script_module(model)._c.dump_to_str(True, False, False)
    except AttributeError:
        graph = model.graph.str()
    write("model_ts_IR.txt", graph)
    write("model_ts_IR_inlined.txt", str(model.inlined_graph))
    if not is_function:
        write("model.txt", str(model))
