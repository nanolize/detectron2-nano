import collections
import warnings

import pytest
import torch
from torch import nn

from detectron2.export import STABLE_ONNX_OPSET_VERSION, TracingAdapter, add_export_config
from detectron2.export.flatten import flatten_to_tuple
from detectron2.structures import Boxes, Instances, ROIMasks, RotatedBoxes


def test_flatten_nested_containers_in_order_and_rebuild():
    obj = [3, ([5, 6], {"name": [7, 9], "name2": 3})]
    res, schema = flatten_to_tuple(obj)
    assert isinstance(res, tuple)
    assert res == (3, 5, 6, 7, 9, 3)
    assert schema(res) == obj
    # the schema rebuilds the same structure from other values of the same length
    assert schema((1, 2, 3, 4, 5, 6)) == [1, ([2, 3], {"name": [4, 5], "name2": 6})]


def test_flatten_dict_orders_values_by_sorted_key():
    res, schema = flatten_to_tuple({"b": 1, "a": [2, 3]})
    assert res == (2, 3, 1)
    assert schema(res) == {"a": [2, 3], "b": 1}

    res, schema = flatten_to_tuple(collections.OrderedDict([("z", 1), ("a", 2)]))
    assert res == (2, 1)
    assert schema(res) == {"a": 2, "z": 1}


def test_flatten_leaves_are_kept_as_single_values():
    for leaf in (5, 2.5, "abc", b"abc", None):
        res, schema = flatten_to_tuple(leaf)
        assert res == (leaf,)
        assert schema(res) == leaf
    # a string is not iterated character by character
    res, schema = flatten_to_tuple(["ab", "c"])
    assert res == ("ab", "c")
    assert schema(res) == ["ab", "c"]


def test_flatten_empty_containers():
    for empty in ([], (), {}):
        res, schema = flatten_to_tuple(empty)
        assert res == ()
        rebuilt = schema(res)
        assert rebuilt == empty
        assert isinstance(rebuilt, type(empty))

    res, schema = flatten_to_tuple([[], [1], {}])
    assert res == (1,)
    assert schema(res) == [[], [1], {}]
    assert schema((8,)) == [[], [8], {}]


def test_flatten_tuple_and_list_rebuild_to_their_own_kind():
    res, schema = flatten_to_tuple((1, (2, [3])))
    assert res == (1, 2, 3)
    rebuilt = schema((7, 8, 9))
    assert rebuilt == (7, (8, [9]))
    assert isinstance(rebuilt, tuple)
    assert isinstance(rebuilt[1], tuple)
    assert isinstance(rebuilt[1][1], list)


def test_flatten_schema_equality_follows_structure():
    _, schema = flatten_to_tuple([3, ([5, 6], {"name": [7, 9], "name2": 3})])
    _, same = flatten_to_tuple([0, ([1, 1], {"name": [2, 2], "name2": 4})])
    _, other_keys = flatten_to_tuple([3, ([5, 6], {"name": [7, 9], "name3": 3})])
    _, other_shape = flatten_to_tuple([3, ([5, 6, 7], {"name": [9], "name2": 3})])
    _, as_tuple = flatten_to_tuple((3, ([5, 6], {"name": [7, 9], "name2": 3})))
    assert schema == same
    assert schema != other_keys
    assert schema != other_shape
    assert schema != as_tuple


def test_flatten_dict_with_non_str_key_is_rejected():
    with pytest.raises(KeyError, match="Only support flattening dictionaries if keys are str."):
        flatten_to_tuple({1: 2})
    with pytest.raises(KeyError, match="keys are str"):
        flatten_to_tuple([{"a": 1}, {"b": 1, 2: 3}])


def test_flatten_schema_rejects_wrong_number_of_values():
    res, schema = flatten_to_tuple([3, ([5, 6], {"name": [7, 9], "name2": 3})])
    assert len(res) == 6
    with pytest.raises(AssertionError, match="Values has length 3 but expect length 6."):
        schema((1, 2, 3))
    with pytest.raises(AssertionError, match="Values has length 7 but expect length 6."):
        schema((1, 2, 3, 4, 5, 6, 7))


def test_flatten_tensor_wrappers_to_their_tensor():
    boxes = Boxes(torch.tensor([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]))
    res, schema = flatten_to_tuple(boxes)
    assert len(res) == 1
    assert torch.equal(res[0], boxes.tensor)
    rebuilt = schema((torch.tensor([[1.0, 1.0, 2.0, 2.0]]),))
    assert isinstance(rebuilt, Boxes)
    assert not isinstance(rebuilt, RotatedBoxes)
    assert torch.equal(rebuilt.tensor, torch.tensor([[1.0, 1.0, 2.0, 2.0]]))

    rotated = RotatedBoxes(torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]]))
    res, schema = flatten_to_tuple(rotated)
    assert len(res) == 1
    assert torch.equal(res[0], rotated.tensor)
    rebuilt = schema(res)
    assert isinstance(rebuilt, RotatedBoxes)
    assert torch.equal(rebuilt.tensor, rotated.tensor)

    masks = ROIMasks(torch.arange(8, dtype=torch.float32).reshape(2, 2, 2))
    res, schema = flatten_to_tuple(masks)
    assert len(res) == 1
    assert torch.equal(res[0], masks.tensor)
    rebuilt = schema(res)
    assert isinstance(rebuilt, ROIMasks)
    assert torch.equal(rebuilt.tensor, masks.tensor)


def test_flatten_instances_fields_sorted_then_image_size():
    inst = Instances(
        (5, 8),
        scores=torch.tensor([0.5, 0.25]),
        pred_boxes=Boxes(torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 3.0, 4.0]])),
    )
    res, schema = flatten_to_tuple({"out": inst, "z": torch.tensor([9])})
    assert len(res) == 4
    # fields in sorted order (pred_boxes, scores), then the image size as a tensor
    assert torch.equal(res[0], inst.pred_boxes.tensor)
    assert torch.equal(res[1], inst.scores)
    assert isinstance(res[2], torch.Tensor)
    assert res[2].tolist() == [5, 8]
    assert res[3].tolist() == [9]

    rebuilt = schema(res)
    assert sorted(rebuilt.keys()) == ["out", "z"]
    new_inst = rebuilt["out"]
    assert isinstance(new_inst, Instances)
    assert sorted(new_inst.get_fields().keys()) == ["pred_boxes", "scores"]
    assert isinstance(new_inst.pred_boxes, Boxes)
    assert torch.equal(new_inst.pred_boxes.tensor, inst.pred_boxes.tensor)
    assert torch.equal(new_inst.scores, inst.scores)
    assert [int(x) for x in new_inst.image_size] == [5, 8]
    assert len(new_inst) == 2


def test_flatten_instances_without_fields_gives_only_image_size():
    res, schema = flatten_to_tuple(Instances((5, 8)))
    assert len(res) == 1
    assert res[0].tolist() == [5, 8]
    rebuilt = schema(res)
    assert isinstance(rebuilt, Instances)
    assert rebuilt.get_fields() == {}
    assert [int(x) for x in rebuilt.image_size] == [5, 8]


class RichModel(nn.Module):
    def forward(self, d, lst):
        return {
            "sum": d["a"] + d["b"],
            "items": [lst[0] * 2, Boxes(lst[1])],
            "inst": Instances((3, 4), scores=d["a"]),
        }


def rich_inputs():
    return (
        {"b": torch.tensor([1.0, 2.0]), "a": torch.tensor([3.0, 4.0])},
        [torch.tensor([5.0]), torch.ones(2, 4)],
    )


def test_adapter_flattens_rich_inputs_and_outputs():
    adapter = TracingAdapter(RichModel(), rich_inputs())
    assert isinstance(adapter, nn.Module)
    flat = adapter.flattened_inputs
    assert isinstance(flat, tuple)
    assert [x.tolist() for x in flat] == [[3.0, 4.0], [1.0, 2.0], [5.0], [[1.0] * 4] * 2]
    # nothing was run yet, so the output schema is not known
    assert adapter.outputs_schema is None

    rebuilt_inputs = adapter.inputs_schema(flat)
    assert isinstance(rebuilt_inputs, tuple) and len(rebuilt_inputs) == 2
    assert sorted(rebuilt_inputs[0].keys()) == ["a", "b"]
    assert rebuilt_inputs[0]["b"].tolist() == [1.0, 2.0]
    assert [x.tolist() for x in rebuilt_inputs[1]] == [[5.0], [[1.0] * 4] * 2]

    out = adapter(*flat)
    assert isinstance(out, tuple)
    # keys sorted: inst (scores, image size), items (tensor, boxes), sum
    assert [x.tolist() for x in out] == [
        [3.0, 4.0],
        [3, 4],
        [10.0],
        [[1.0] * 4] * 2,
        [4.0, 6.0],
    ]
    rich = adapter.outputs_schema(out)
    assert sorted(rich.keys()) == ["inst", "items", "sum"]
    assert rich["sum"].tolist() == [4.0, 6.0]
    assert rich["items"][0].tolist() == [10.0]
    assert isinstance(rich["items"][1], Boxes)
    assert rich["items"][1].tensor.tolist() == [[1.0] * 4] * 2
    assert isinstance(rich["inst"], Instances)
    assert rich["inst"].scores.tolist() == [3.0, 4.0]


def test_adapter_forward_generalizes_to_new_flat_inputs_and_can_be_traced():
    adapter = TracingAdapter(RichModel(), rich_inputs())
    new_flat = (
        torch.tensor([10.0, 20.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([2.0]),
        torch.zeros(3, 4),
    )
    expected = [[10.0, 20.0], [3, 4], [4.0], [[0.0] * 4] * 3, [11.0, 21.0]]
    assert [x.tolist() for x in adapter(*new_flat)] == expected

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(adapter, adapter.flattened_inputs)
    traced_out = traced(*new_flat)
    assert [x.tolist() for x in traced_out] == expected
    rich = adapter.outputs_schema(traced_out)
    assert rich["sum"].tolist() == [11.0, 21.0]
    assert rich["items"][1].tensor.shape == (3, 4)
    assert rich["inst"].scores.tolist() == [10.0, 20.0]


def test_adapter_single_non_tuple_input_and_repeated_calls():
    class AddOne(nn.Module):
        def forward(self, x):
            return x + 1

    adapter = TracingAdapter(AddOne(), torch.tensor([1.0]))
    assert len(adapter.flattened_inputs) == 1
    assert adapter.flattened_inputs[0].tolist() == [1.0]
    first = adapter(*adapter.flattened_inputs)
    assert isinstance(first, tuple) and len(first) == 1
    assert first[0].tolist() == [2.0]
    schema = adapter.outputs_schema
    assert schema is not None
    second = adapter(torch.tensor([5.0, 6.0]))
    assert second[0].tolist() == [6.0, 7.0]
    assert adapter.outputs_schema == schema
    assert adapter.outputs_schema(second).tolist() == [6.0, 7.0]


def test_adapter_without_inputs():
    class Const(nn.Module):
        def forward(self):
            return torch.tensor([1.0, 2.0])

    adapter = TracingAdapter(Const(), ())
    assert adapter.flattened_inputs == ()
    out = adapter()
    assert len(out) == 1
    assert out[0].tolist() == [1.0, 2.0]


def test_adapter_forward_runs_without_grad():
    torch.manual_seed(0)
    linear = nn.Linear(2, 1)
    x = torch.ones(1, 2)
    assert linear(x).requires_grad
    adapter = TracingAdapter(linear, x)
    out = adapter(*adapter.flattened_inputs)
    assert not out[0].requires_grad
    assert torch.allclose(out[0], linear(x).detach())


def test_adapter_uses_inference_func():
    class AddOne(nn.Module):
        def forward(self, x):
            return x + 1

    calls = []

    def inference_func(model, x):
        calls.append(isinstance(model, AddOne))
        return {"y": model(x) * 10}

    adapter = TracingAdapter(AddOne(), torch.tensor([1.0]), inference_func=inference_func)
    out = adapter(torch.tensor([2.0]))
    assert calls == [True]
    assert len(out) == 1
    assert out[0].tolist() == [30.0]
    rich = adapter.outputs_schema(out)
    assert list(rich.keys()) == ["y"]
    assert rich["y"].tolist() == [30.0]


def test_adapter_unwraps_data_parallel():
    class AddOne(nn.Module):
        def forward(self, x):
            return x + 1

    adapter = TracingAdapter(nn.DataParallel(AddOne()), torch.tensor([1.0]))
    assert isinstance(adapter.model, AddOne)
    assert adapter(torch.tensor([3.0]))[0].tolist() == [4.0]


def test_adapter_rejects_non_tensor_inputs_by_default():
    class First(nn.Module):
        def forward(self, x, other):
            return x

    with pytest.raises(ValueError, match="Inputs for tracing must only contain tensors. Got a"):
        TracingAdapter(First(), (torch.tensor([1.0]), "s"))
    with pytest.raises(ValueError, match="must only contain tensors"):
        TracingAdapter(First(), 3)
    with pytest.raises(ValueError, match="must only contain tensors"):
        TracingAdapter(First(), (torch.tensor([1.0]), 3), allow_non_tensor=False)


def test_adapter_rejects_non_tensor_outputs_by_default():
    class WithNumber(nn.Module):
        def forward(self, x):
            return x, 3

    adapter = TracingAdapter(WithNumber(), torch.tensor([1.0]))
    with pytest.raises(
        ValueError,
        match="Model cannot be traced because some model outputs cannot flatten to tensors.",
    ):
        adapter(torch.tensor([1.0]))


def test_adapter_allow_non_tensor_filters_outputs():
    class WithNumber(nn.Module):
        def forward(self, x):
            return x, 3

    adapter = TracingAdapter(WithNumber(), torch.tensor([1.0]), allow_non_tensor=True)
    # the inputs are all tensors, so the adapter still generalizes to new inputs
    out = adapter(torch.tensor([4.0]))
    assert len(out) == 1
    assert out[0].tolist() == [4.0]
    assert adapter.outputs_schema is None


def test_adapter_allow_non_tensor_filters_inputs_and_pins_them():
    class First(nn.Module):
        def forward(self, d, number):
            return d["x"] * number

    data = ({"x": torch.tensor([5.0, 8.0]), "n": "ignored"}, 3)
    adapter = TracingAdapter(First(), data, allow_non_tensor=True)
    assert len(adapter.flattened_inputs) == 1
    assert adapter.flattened_inputs[0].tolist() == [5.0, 8.0]
    assert adapter.inputs_schema is None

    out = adapter(*adapter.flattened_inputs)
    assert out[0].tolist() == [15.0, 24.0]
    # the same call again still works
    assert adapter(*adapter.flattened_inputs)[0].tolist() == [15.0, 24.0]

    with pytest.raises(ValueError, match="cannot generalize to other inputs"):
        adapter(data[0]["x"].clone())
    with pytest.raises(ValueError, match="TracingAdapter does not contain valid inputs_schema."):
        adapter()
    with pytest.raises(ValueError, match="must be traced with `.flattened_inputs`"):
        adapter(adapter.flattened_inputs[0], adapter.flattened_inputs[0])


def test_adapter_rejects_changed_output_structure():
    class Varying(nn.Module):
        def forward(self, x):
            if x.sum() > 0:
                return [x]
            return (x, x)

    adapter = TracingAdapter(Varying(), torch.tensor([1.0]))
    assert adapter(torch.tensor([1.0]))[0].tolist() == [1.0]
    with pytest.raises(AssertionError, match="Model should always return outputs with the same"):
        adapter(torch.tensor([-1.0]))


def test_adapter_rejects_wrong_number_of_flat_inputs():
    class AddOne(nn.Module):
        def forward(self, x):
            return x + 1

    adapter = TracingAdapter(AddOne(), torch.tensor([1.0]))
    with pytest.raises(AssertionError, match="Values has length 2 but expect length 1."):
        adapter(torch.tensor([1.0]), torch.tensor([1.0]))


def test_add_export_config_warns_and_returns_its_argument():
    cfg = {"MODEL": "x"}
    with pytest.warns(DeprecationWarning, match="add_export_config has been deprecated") as rec:
        out = add_export_config(cfg)
    assert out == {"MODEL": "x"}
    assert cfg == {"MODEL": "x"}
    assert len(rec) == 1
    assert str(rec[0].message) == (
        "add_export_config has been deprecated and behaves as no-op function."
    )
    with pytest.warns(DeprecationWarning):
        assert add_export_config(None) is None


def test_stable_onnx_opset_version():
    assert STABLE_ONNX_OPSET_VERSION == 11
