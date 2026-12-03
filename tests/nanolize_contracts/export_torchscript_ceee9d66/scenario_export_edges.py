import os

import torch
from torch import Tensor, nn

from detectron2.export import (
    TracingAdapter,
    add_export_config,
    dump_torchscript_IR,
    scripting_with_instances,
)
from detectron2.export.flatten import flatten_to_tuple
from detectron2.export.torchscript_patch import patch_instances
from detectron2.structures import Boxes, Instances


class AddOne(nn.Module):
    def forward(self, x):
        return x + 1


class WithNumber(nn.Module):
    def forward(self, x):
        return x, 3


class Varying(nn.Module):
    def forward(self, x):
        if x.sum() > 0:
            return [x]
        return (x, x)


class KeepConfident(nn.Module):
    def forward(self, boxes: Tensor, scores: Tensor):
        inst = Instances((10, 20))
        inst.pred_boxes = Boxes(boxes)
        inst.scores = scores
        return inst[inst.scores > 0.5]


def scenario_flatten_mixed_nested_containers():
    res, schema = flatten_to_tuple({"b": [1, (2, "x")], "a": {"z": None, "y": b"q"}, "c": []})
    return [res, schema(res)]


def scenario_flatten_bare_string():
    res, schema = flatten_to_tuple("hello")
    return [res, schema(res)]


def scenario_flatten_list_of_empty_containers():
    res, schema = flatten_to_tuple([[], (), {}])
    return [res, schema(res)]


def scenario_flatten_dict_with_int_key():
    return flatten_to_tuple({"a": 1, 2: 3})


def scenario_flatten_schema_called_with_too_few_values():
    res, schema = flatten_to_tuple([1, [2, 3]])
    return schema(res[:2])


def scenario_flatten_schema_called_with_too_many_values():
    res, schema = flatten_to_tuple({"a": 1})
    return schema((1, 2))


def scenario_flatten_instances_with_boxes():
    inst = Instances((5, 8), scores=torch.tensor([0.5]), pred_boxes=Boxes(torch.ones(1, 4)))
    res, schema = flatten_to_tuple([inst, 7])
    rebuilt = schema(res)
    return [
        [x.tolist() if isinstance(x, torch.Tensor) else x for x in res],
        sorted(rebuilt[0].get_fields().keys()),
        rebuilt[0].pred_boxes.tensor.tolist(),
        rebuilt[1],
    ]


def scenario_adapter_int_input():
    return TracingAdapter(AddOne(), 3)


def scenario_adapter_string_inside_dict_input():
    return TracingAdapter(AddOne(), ({"x": torch.tensor([1.0]), "name": "n"},))


def scenario_adapter_output_with_number():
    adapter = TracingAdapter(WithNumber(), torch.tensor([1.0]))
    return adapter(torch.tensor([1.0]))


def scenario_adapter_output_with_number_allowed():
    adapter = TracingAdapter(WithNumber(), torch.tensor([1.0]), allow_non_tensor=True)
    out = adapter(torch.tensor([2.0]))
    return [[x.tolist() for x in out], adapter.outputs_schema is None]


def scenario_adapter_output_structure_changes_on_second_call():
    adapter = TracingAdapter(Varying(), torch.tensor([1.0]))
    adapter(torch.tensor([1.0]))
    return adapter(torch.tensor([-1.0]))


def scenario_adapter_non_tensor_inputs_allowed_then_other_tensor():
    adapter = TracingAdapter(
        WithNumber(),
        (torch.tensor([1.0]), 3),
        inference_func=lambda model, x, n: model(x),
        allow_non_tensor=True,
    )
    first = adapter(*adapter.flattened_inputs)
    print([x.tolist() for x in first])
    return adapter(torch.tensor([1.0]))


def scenario_adapter_too_many_flat_inputs():
    adapter = TracingAdapter(AddOne(), torch.tensor([1.0]))
    return adapter(torch.tensor([1.0]), torch.tensor([2.0]))


def scenario_adapter_dict_output_keys_sorted():
    adapter = TracingAdapter(
        AddOne(),
        torch.tensor([1.0]),
        inference_func=lambda model, x: {"b": model(x), "a": [x, x * 3]},
    )
    out = adapter(torch.tensor([2.0]))
    rebuilt = adapter.outputs_schema(out)
    return [[x.tolist() for x in out], sorted(rebuilt.keys()), rebuilt["b"].tolist()]


def scenario_add_export_config_called_with_string():
    return add_export_config("cfg")


def scenario_scripting_model_in_training_mode():
    return scripting_with_instances(KeepConfident(), {"pred_boxes": Boxes, "scores": Tensor})


def scenario_scripting_keeps_confident_instances():
    scripted = scripting_with_instances(
        KeepConfident().eval(), {"pred_boxes": Boxes, "scores": Tensor}
    )
    out = scripted(
        torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 3.0, 3.0]]), torch.tensor([0.75, 0.25])
    )
    fields = out.get_fields()
    return [
        tuple(out.image_size),
        len(out),
        out.has("scores"),
        out.has("other"),
        {k: fields[k].tolist() for k in sorted(fields)},
    ]


def scenario_patched_instances_len_without_fields_set():
    with patch_instances({"a": Tensor}) as new_instances:
        return len(new_instances((1, 2)))


def scenario_patched_instances_read_unset_field():
    with patch_instances({"a": Tensor, "b": Boxes}) as new_instances:
        x = new_instances((1, 2))
        x.a = torch.tensor([1.0])
        return x.b


def scenario_patched_instances_from_instances_unknown_field():
    with patch_instances({"a": Tensor}) as new_instances:
        name = new_instances.__name__
        try:
            new_instances.from_instances(Instances((5, 6), q=torch.tensor([1.0])))
        except AssertionError as e:
            return str(e).replace(name, "<class name>")


def scenario_patched_instances_index_cat_and_fields():
    with patch_instances({"a": Tensor, "b": Boxes}) as new_instances:
        x = new_instances((3, 4))
        x.a = torch.tensor([1.0, 2.0, 3.0])
        picked = x[torch.tensor([True, False, True])]
        joined = x.cat([picked, x])
        return [
            picked.a.tolist(),
            joined.a.tolist(),
            joined.has("b"),
            len(joined),
            {k: v.tolist() for k, v in joined.get_fields().items()},
        ]


def scenario_dump_ir_script_function(tmp_path):
    @torch.jit.script
    def scale(x, y):
        return x * y

    target = os.path.join(str(tmp_path), "a", "b")
    dump_torchscript_IR(scale, target)
    with open(os.path.join(target, "model_ts_code.txt"), encoding="utf-8", newline="") as f:
        code = f.read()
    return [sorted(os.listdir(target)), code]


def scenario_dump_ir_scripted_module_code(tmp_path):
    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = AddOne()
            self.second = AddOne()

        def forward(self, x):
            return self.second(self.first(x))

    dump_torchscript_IR(torch.jit.script(Outer()), str(tmp_path))
    with open(os.path.join(str(tmp_path), "model_ts_code.txt"), encoding="utf-8", newline="") as f:
        code = f.read()
    headers = [line for line in code.split("\n") if line.startswith("Code for ")]
    return [sorted(os.listdir(str(tmp_path))), headers, code.count("-" * 80)]
