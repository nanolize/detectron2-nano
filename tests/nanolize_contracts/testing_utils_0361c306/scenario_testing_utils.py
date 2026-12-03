import io
import unittest
import warnings
import onnx
import torch
from onnx import TensorProto, helper

from detectron2.config import LazyCall, instantiate
from detectron2.layers import ShapeSpec
from detectron2.structures import Boxes, Instances
from detectron2.utils.testing import (
    assert_instances_allclose,
    convert_scripted_instances,
    get_model_no_weights,
    has_dynamic_axes,
    random_boxes,
    register_custom_op_onnx_export,
    reload_lazy_config,
    skipIfUnsupportedMinOpsetVersion,
    unregister_custom_op_onnx_export,
)


def onnx_model(input_dims, output_dims):
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "graph",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_dims)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_dims)],
    )
    return helper.make_model(graph)


def relu_op_types():
    buffer = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(torch.nn.ReLU(), (torch.ones(2),), buffer, opset_version=11)
    return [node.op_type for node in onnx.load_from_string(buffer.getvalue()).graph.node]


def sigmoid_symbolic(g, x):
    return g.op("Sigmoid", x)


class OpsetHolder:
    def __init__(self, opset_version):
        self.opset_version = opset_version


def scenario_random_boxes_zero_boxes():
    boxes = random_boxes(0, device="cpu")
    return [list(boxes.shape), str(boxes.dtype), boxes.tolist()]


def scenario_random_boxes_three_boxes_max_coord_one():
    boxes = random_boxes(3, 1, device="cpu")
    return [list(boxes.shape), boxes.tolist()]


def scenario_random_boxes_seed_seven_five_boxes_max_coord_twenty():
    torch.manual_seed(7)
    boxes = random_boxes(5, 20, device="cpu")
    return [[round(v, 3) for v in row] for row in boxes.tolist()]


def scenario_random_boxes_seed_one_two_calls_of_two_boxes():
    torch.manual_seed(1)
    first = random_boxes(2, device="cpu")
    second = random_boxes(2, device="cpu")
    return [[[round(v, 2) for v in row] for row in boxes.tolist()] for boxes in (first, second)]


def scenario_has_dynamic_axes_static_dimension_values():
    return has_dynamic_axes(onnx_model([2, 3], [2, 3]))


def scenario_has_dynamic_axes_named_and_static_dimensions_mixed():
    return has_dynamic_axes(onnx_model(["batch", 3], ["batch", 3]))


def scenario_has_dynamic_axes_numeric_name_in_output_only():
    return has_dynamic_axes(onnx_model(["batch"], ["batch", "7"]))


def scenario_has_dynamic_axes_inputs_without_shape():
    return has_dynamic_axes(onnx_model(None, None))


def scenario_allclose_message_with_trailing_newline_and_size_mismatch():
    assert_instances_allclose(Instances((4, 5)), Instances((5, 4)), msg="outputs differ\n")


def scenario_allclose_fields_missing_on_first_instances():
    first = Instances((4, 5))
    second = Instances((4, 5), scores=torch.tensor([0.5]), pred_classes=torch.tensor([1]))
    assert_instances_allclose(first, second)


def scenario_allclose_size_mismatch_reported_before_field_mismatch():
    first = Instances((4, 5), scores=torch.tensor([0.5]))
    second = Instances((4, 6), pred_classes=torch.tensor([1]))
    assert_instances_allclose(first, second, size_as_tensor=True)


def scenario_allclose_boxes_differ_by_one_pixel_with_custom_message():
    first = Instances((9, 9), pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 5.0, 5.0]])))
    second = Instances((9, 9), pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 5.0, 6.0]])))
    assert_instances_allclose(first, second, msg="traced vs. eager:")


def scenario_allclose_tuple_field():
    first = Instances((9, 9), names=("a", "b"))
    assert_instances_allclose(first, first)


def scenario_allclose_dict_in_place_of_instances():
    assert_instances_allclose({"image_size": (9, 9)}, Instances((9, 9)))


def scenario_convert_scripted_instances_list_argument():
    convert_scripted_instances([Instances((9, 9))])


def scenario_min_opset_11_on_object_with_opset_10():
    decorated = skipIfUnsupportedMinOpsetVersion(11)(lambda case: "ran")
    return decorated(OpsetHolder(10))


def scenario_min_opset_11_on_object_with_opset_11():
    decorated = skipIfUnsupportedMinOpsetVersion(11)(lambda case: "ran")
    return decorated(OpsetHolder(11))


def scenario_min_opset_16_current_opset_13_object_without_opset():
    decorated = skipIfUnsupportedMinOpsetVersion(16, 13)(lambda case: "ran")
    return decorated(unittest.TestCase())


def scenario_register_then_unregister_relu_symbolic_min_version_99():
    try:
        register_custom_op_onnx_export("::relu", sigmoid_symbolic, 11, "99.0.0")
        registered = relu_op_types()
        unregister_custom_op_onnx_export("::relu", 11, "99.0.0")
        return [registered, relu_op_types()]
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.unregister_custom_op_symbolic("::relu", 11)


def scenario_register_relu_symbolic_min_version_1_0_0():
    try:
        register_custom_op_onnx_export("::relu", sigmoid_symbolic, 11, "1.0.0")
        return relu_op_types()
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.unregister_custom_op_symbolic("::relu", 11)


def scenario_get_model_no_weights_unknown_yaml_config():
    get_model_no_weights("NoSuchFolder/no_such_model.yaml")


def scenario_get_model_no_weights_unknown_lazy_config():
    get_model_no_weights("common/models/no_such_model.py")


def scenario_reload_lazy_config_shape_spec_call():
    reloaded = reload_lazy_config(LazyCall(ShapeSpec)(channels=3, stride=2))
    return [sorted(reloaded.keys()), repr(instantiate(reloaded))]
