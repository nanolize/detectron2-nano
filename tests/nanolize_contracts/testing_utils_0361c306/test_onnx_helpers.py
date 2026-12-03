import io
import warnings
import onnx
import pytest
import torch
from onnx import TensorProto, helper

from detectron2.utils.testing import (
    has_dynamic_axes,
    register_custom_op_onnx_export,
    unregister_custom_op_onnx_export,
)

# a torch release that does not exist yet, and one older than any that runs this code
FUTURE_TORCH = "99.0.0"
ANCIENT_TORCH = "1.0.0"


def make_model(input_dims: list, output_dims: list) -> onnx.ModelProto:
    """An ONNX model with one input and one output; a str is a named (dynamic) dimension."""
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_dims)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_dims)],
    )
    return helper.make_model(graph)


def sigmoid_symbolic(g, x):
    return g.op("Sigmoid", x)


def exported_relu_op_types() -> list:
    """Export a ReLU module at opset 11 and return the operators of the ONNX graph."""
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(torch.nn.ReLU(), (torch.ones(2),), buffer, opset_version=11)
    return [node.op_type for node in onnx.load_from_string(buffer.getvalue()).graph.node]


def remove_relu_symbolic() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.unregister_custom_op_symbolic("::relu", 11)


def test_has_dynamic_axes_named_dimensions() -> None:
    assert has_dynamic_axes(make_model(["batch", "height"], ["batch", "height"])) is True


def test_has_dynamic_axes_numeric_dimension_name_in_input() -> None:
    assert has_dynamic_axes(make_model(["3", "height"], ["batch", "height"])) is False


def test_has_dynamic_axes_numeric_dimension_name_in_output() -> None:
    assert has_dynamic_axes(make_model(["batch"], ["batch", "7"])) is False


def test_has_dynamic_axes_numeric_dimension_names_everywhere() -> None:
    assert has_dynamic_axes(make_model(["1", "2"], ["1", "2"])) is False


def test_has_dynamic_axes_scalar_input_and_output() -> None:
    # tensors of rank 0 have no axis that could be static
    assert has_dynamic_axes(make_model([], [])) is True


def test_has_dynamic_axes_graph_without_inputs_and_outputs() -> None:
    empty = helper.make_model(helper.make_graph([], "empty", [], []))
    assert has_dynamic_axes(empty) is True


def test_has_dynamic_axes_several_inputs_one_numeric() -> None:
    def info(name: str, dims: list) -> onnx.ValueInfoProto:
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    def model(second_input_dims: list) -> onnx.ModelProto:
        graph = helper.make_graph(
            [helper.make_node("Add", ["a", "b"], ["y"])],
            "graph",
            [info("a", ["n", "c"]), info("b", second_input_dims)],
            [info("y", ["n", "c"])],
        )
        return helper.make_model(graph)

    assert has_dynamic_axes(model(["n", "c"])) is True
    assert has_dynamic_axes(model(["n", "4"])) is False


def test_register_and_unregister_custom_op_for_older_torch(capsys) -> None:
    try:
        assert exported_relu_op_types() == ["Relu"]
        capsys.readouterr()

        # torch is older than the given version: the symbolic is registered
        assert register_custom_op_onnx_export("::relu", sigmoid_symbolic, 11, FUTURE_TORCH) is None
        assert capsys.readouterr().out == "_register_custom_op_onnx_export(::relu, 11) succeeded.\n"
        assert exported_relu_op_types() == ["Sigmoid"]

        # torch is at least the given version: nothing is unregistered
        assert unregister_custom_op_onnx_export("::relu", 11, ANCIENT_TORCH) is None
        assert capsys.readouterr().out == ""
        assert exported_relu_op_types() == ["Sigmoid"]

        # torch is older than the given version: the symbolic is unregistered
        assert unregister_custom_op_onnx_export("::relu", 11, FUTURE_TORCH) is None
        assert (
            capsys.readouterr().out == "_unregister_custom_op_onnx_export(::relu, 11) succeeded.\n"
        )
        assert exported_relu_op_types() == ["Relu"]
    finally:
        remove_relu_symbolic()


@pytest.mark.parametrize("min_version", [ANCIENT_TORCH, "installed"])
def test_register_custom_op_is_skipped_for_recent_torch(capsys, min_version) -> None:
    if min_version == "installed":
        # the boundary: torch is exactly the given version
        min_version = torch.__version__.split("+")[0]
    try:
        capsys.readouterr()
        assert register_custom_op_onnx_export("::relu", sigmoid_symbolic, 11, min_version) is None
        assert capsys.readouterr().out == ""
        assert exported_relu_op_types() == ["Relu"]
        assert unregister_custom_op_onnx_export("::relu", 11, min_version) is None
        assert capsys.readouterr().out == ""
        assert exported_relu_op_types() == ["Relu"]
    finally:
        remove_relu_symbolic()


def test_register_custom_op_names_op_and_opset_in_message(capsys) -> None:
    try:
        capsys.readouterr()
        register_custom_op_onnx_export("::sigmoid", sigmoid_symbolic, 13, FUTURE_TORCH)
        assert (
            capsys.readouterr().out == "_register_custom_op_onnx_export(::sigmoid, 13) succeeded.\n"
        )
        unregister_custom_op_onnx_export("::sigmoid", 13, FUTURE_TORCH)
        assert (
            capsys.readouterr().out
            == "_unregister_custom_op_onnx_export(::sigmoid, 13) succeeded.\n"
        )
        # the relu symbolic was not touched by either call
        assert exported_relu_op_types() == ["Relu"]
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.unregister_custom_op_symbolic("::sigmoid", 13)
