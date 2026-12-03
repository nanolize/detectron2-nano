# Copyright (c) Facebook, Inc. and its affiliates.
import io
import numpy as np
import os
import re
import tempfile
import unittest
from typing import Callable
import torch
import torch.onnx.symbolic_helper as sym_help
from torch._C import ListType
from torch.onnx import register_custom_op_symbolic

from detectron2 import model_zoo
from detectron2.config import CfgNode
from detectron2.config.lazy import LazyConfig
from detectron2.config.instantiate import instantiate
from detectron2.data.catalog import DatasetCatalog
from detectron2.data.detection_utils import read_image
from detectron2.modeling import build_model
from detectron2.structures.boxes import Boxes
from detectron2.structures import Instances, ROIMasks
from detectron2.utils.file_io import PathManager
from detectron2.utils.torch_version_utils import min_torch_version

# Helpers for tests only.


def get_model_no_weights(config_path):
    cfg = model_zoo.get_config(config_path)
    if isinstance(cfg, CfgNode):
        if not torch.cuda.is_available():
            cfg.MODEL.DEVICE = "cpu"
        return build_model(cfg)
    return instantiate(cfg.model)


def random_boxes(num_boxes, max_coord=100, device="cpu"):
    """Returns an Nx4 tensor of XYXY boxes with coordinates < max_coord and sides >= 1."""
    boxes = torch.rand(num_boxes, 4, device=device) * (max_coord * 0.5)
    boxes.clamp_(min=1.0)  # tiny boxes make box regression numerically unstable
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def get_sample_coco_image(tensor=True):
    """Returns a BGR image: a 3xHxW tensor, or an HxWx3 array if not `tensor`."""
    try:
        file_name = DatasetCatalog.get("coco_2017_val_100")[0]["file_name"]
        if not PathManager.exists(file_name):
            raise FileNotFoundError()
    except IOError:
        # Without the dataset the image is downloaded.
        file_name = PathManager.get_local_path(
            "http://images.cocodataset.org/train2017/000000000009.jpg"
        )
    ret = read_image(file_name, format="BGR")
    if tensor:
        ret = torch.from_numpy(np.ascontiguousarray(ret.transpose(2, 0, 1)))
    return ret


def convert_scripted_instances(instances):
    assert hasattr(
        instances, "image_size"
    ), f"Expect an Instances object, but got {type(instances)}!"
    ret = Instances(instances.image_size)
    for name in instances._field_names:
        val = getattr(instances, "_" + name, None)
        if val is not None:
            ret.set(name, val)
    return ret


def assert_instances_allclose(input, other, *, rtol=1e-5, msg="", size_as_tensor=False):
    """`size_as_tensor` compares the image sizes as tensors, as the outputs of tracing need."""
    if not isinstance(input, Instances):
        input = convert_scripted_instances(input)
    if not isinstance(other, Instances):
        other = convert_scripted_instances(other)

    msg = msg.rstrip() + " " if msg else "Two Instances are different! "

    size_error_msg = msg + f"image_size is {input.image_size} vs. {other.image_size}!"
    if size_as_tensor:
        assert torch.equal(
            torch.tensor(input.image_size), torch.tensor(other.image_size)
        ), size_error_msg
    else:
        assert input.image_size == other.image_size, size_error_msg
    fields = sorted(input.get_fields().keys())
    fields_other = sorted(other.get_fields().keys())
    assert fields == fields_other, msg + f"Fields are {fields} vs {fields_other}!"

    for f in fields:
        val1, val2 = input.get(f), other.get(f)
        if isinstance(val1, (Boxes, ROIMasks)):
            # Box coordinates are O(100), which allows a larger tolerance.
            assert torch.allclose(val1.tensor, val2.tensor, atol=100 * rtol), (
                msg + f"Field {f} differs too much!"
            )
        elif isinstance(val1, torch.Tensor):
            if val1.dtype.is_floating_point:
                mag = torch.abs(val1).max().cpu().item()
                assert torch.allclose(val1, val2, atol=mag * rtol), (
                    msg + f"Field {f} differs too much!"
                )
            else:
                assert torch.equal(val1, val2), msg + f"Field {f} is different!"
        else:
            raise ValueError(f"Don't know how to compare type {type(val1)}")


def reload_script_model(module):
    buffer = io.BytesIO()
    torch.jit.save(module, buffer)
    buffer.seek(0)
    return torch.jit.load(buffer)


def reload_lazy_config(cfg):
    with tempfile.TemporaryDirectory(prefix="detectron2") as d:
        fname = os.path.join(d, "d2_cfg_test.yaml")
        LazyConfig.save(cfg, fname)
        return LazyConfig.load(fname)


def has_dynamic_axes(onnx_model):
    return all(
        not dim.dim_param.isnumeric()
        for value in [*onnx_model.graph.input, *onnx_model.graph.output]
        for dim in value.type.tensor_type.shape.dim
    )


def register_custom_op_onnx_export(
    opname: str, symbolic_fn: Callable, opset_version: int, min_version: str
) -> None:
    """
    Registers `symbolic_fn` as the ONNX symbolic `opname`-`opset_version`, only when
    PyTorch is older than `min_version`. The caller has to unregister it afterwards.
    """
    if min_torch_version(min_version):
        return
    register_custom_op_symbolic(opname, symbolic_fn, opset_version)
    print(f"_register_custom_op_onnx_export({opname}, {opset_version}) succeeded.")


def _unregister_custom_op_symbolic(symbolic_name, opset_version):
    """torch.onnx.unregister_custom_op_symbolic for PyTorch < 1.10, which has none."""
    import torch.onnx.symbolic_registry as sym_registry
    from torch.onnx.symbolic_helper import _onnx_main_opset, _onnx_stable_opsets

    try:
        from torch.onnx.utils import get_ns_op_name_from_custom_op

        ns, op_name = get_ns_op_name_from_custom_op(symbolic_name)
    except ImportError as import_error:
        if not re.match(r"^[a-zA-Z0-9-_]*::[a-zA-Z-_]+[a-zA-Z0-9-_]*$", symbolic_name):
            raise ValueError(
                f"Invalid symbolic name {symbolic_name}. Must be `domain::name`"
            ) from import_error
        ns, op_name = symbolic_name.split("::")
        if ns == "onnx":
            raise ValueError(f"{ns} domain cannot be modified.") from import_error
        if ns == "aten":
            ns = ""

    for ver in _onnx_stable_opsets + [_onnx_main_opset]:
        if ver < opset_version:
            continue
        try:
            sym_registry.unregister_op(op_name, ns, ver)
        except AttributeError as attribute_error:
            if not sym_registry.is_registered_op(op_name, ns, ver):
                raise RuntimeError(f"The opname {op_name} is not registered.") from attribute_error
            del sym_registry._registry[(ns, ver)][op_name]
            if not sym_registry._registry[(ns, ver)]:
                del sym_registry._registry[(ns, ver)]


def unregister_custom_op_onnx_export(opname: str, opset_version: int, min_version: str) -> None:
    """
    Unregisters the ONNX symbolic `opname`-`opset_version`, only when PyTorch is older
    than `min_version`. The caller must have registered it before.
    """
    try:
        from torch.onnx import unregister_custom_op_symbolic
    except ImportError:
        unregister_custom_op_symbolic = _unregister_custom_op_symbolic

    if min_torch_version(min_version):
        return
    unregister_custom_op_symbolic(opname, opset_version)
    print(f"_unregister_custom_op_onnx_export({opname}, {opset_version}) succeeded.")


skipIfOnCPUCI = unittest.skipIf(
    os.environ.get("CI") and not torch.cuda.is_available(),
    "The test is too slow on CPUs and will be executed on CircleCI's GPU jobs.",
)


def skipIfUnsupportedMinOpsetVersion(min_opset_version, current_opset_version=None):
    """Skips a test method when the opset version (self.opset_version, else the argument) is older."""

    def skip_dec(func):
        def wrapper(self):
            try:
                opset_version = self.opset_version
            except AttributeError:
                opset_version = current_opset_version
            if opset_version < min_opset_version:
                raise unittest.SkipTest(
                    f"Unsupported opset_version {opset_version}"
                    f", required is {min_opset_version}"
                )
            return func(self)

        return wrapper

    return skip_dec


def skipIfUnsupportedMinTorchVersion(min_version):
    reason = f"module 'torch' has __version__ {torch.__version__}" f", required is: {min_version}"
    return unittest.skipIf(not min_torch_version(min_version), reason)


def _pytorch1111_symbolic_opset9_to(g, self, *args):
    """The symbolic of aten::to() for tests with PyTorch < 1.11.1."""
    num_args = len(args)

    def const_dtype(idx):
        return sym_help._get_const(args[idx], "i", "dtype")

    # The overloads of aten::to by their number of arguments after the tensor:
    #   4: (dtype | device | tensor, non_blocking, copy, memory_format)
    #   5: (device, dtype, non_blocking, copy, memory_format)
    #   6, 7: (dtype, layout, device, [pin_memory,] non_blocking, copy, memory_format)
    # A dtype of None makes the call a cast of the device alone, which ONNX ignores.
    if num_args == 4:
        device_only = (
            args[0].node().kind() == "prim::device"
            or args[0].type().isSubtypeOf(ListType.ofInts())
            or (
                sym_help._is_value(args[0])
                and args[0].node().kind() == "onnx::Constant"
                and isinstance(args[0].node()["value"], str)
            )
        )
    elif num_args == 5:
        device_only = const_dtype(1) is None
    elif num_args in (6, 7):
        device_only = const_dtype(0) is None
    else:
        return sym_help._onnx_unsupported("Unknown aten::to signature")
    if device_only:
        return self

    if num_args == 4:
        # args[0] can be an onnx::Constant that holds a tensor instead of an int.
        dtype = args[0]
        if sym_help._is_value(args[0]) and args[0].node().kind() == "onnx::Constant":
            tval = args[0].node()["value"]
            if isinstance(tval, torch.Tensor):
                dtype = int(tval.item()) if len(tval.shape) == 0 else tval

        if sym_help._is_value(dtype) or isinstance(dtype, torch.Tensor):
            dtype = args[0].type().scalarType()
            return g.op("Cast", self, to_i=sym_help.cast_pytorch_to_onnx[dtype])
    else:
        dtype = const_dtype(1 if num_args == 5 else 0)
    return g.op("Cast", self, to_i=sym_help.scalar_type_to_onnx[dtype])


def _pytorch1111_symbolic_opset9_repeat_interleave(g, self, repeats, dim=None, output_size=None):
    """The symbolic of aten::repeat_interleave() for tests with PyTorch < 1.11.1."""
    from torch.onnx.symbolic_opset9 import expand, unsqueeze

    def long_constant(values):
        return g.op("Constant", value_t=torch.LongTensor(values))

    def unsupported(msg):
        return sym_help._onnx_opset_unsupported_detailed("repeat_interleave", 9, 13, msg)

    input = self
    if sym_help._is_none(dim):
        # Without dim the input is flattened and the output is flat.
        input = sym_help._reshape_helper(g, self, g.op("Constant", value_t=torch.tensor([-1])))
        dim = 0
    else:
        dim = sym_help._maybe_get_scalar(dim)

    repeats_dim = sym_help._get_tensor_rank(repeats)
    repeats_sizes = sym_help._get_tensor_sizes(repeats)
    input_sizes = sym_help._get_tensor_sizes(input)
    for value, name in (
        (repeats_dim, "repeats rank"),
        (repeats_sizes, "repeats size"),
        (input_sizes, "input size"),
    ):
        if value is None:
            raise RuntimeError(
                f"Unsupported: ONNX export of repeat_interleave for unknown {name}."
            )

    input_sizes_temp = input_sizes.copy()
    for idx, input_size in enumerate(input_sizes):
        if input_size is None:
            input_sizes[idx], input_sizes_temp[idx] = 0, -1

    if repeats_dim == 0 or (repeats_dim == 1 and repeats_sizes[0] == 1):
        # An int or a tensor of one value.
        if not sym_help._is_tensor(repeats):
            repeats = long_constant(repeats)
        if input_sizes[dim] == 0:
            return unsupported("Unsupported along dimension with unknown input size")
        reps = input_sizes[dim]
        repeats = expand(g, repeats, g.op("Constant", value_t=torch.tensor([reps])), None)
    elif repeats_dim == 1:
        if input_sizes[dim] == 0:
            return unsupported("Unsupported along dimension with unknown input size")
        if repeats_sizes[0] is None:
            return unsupported("Unsupported for cases with dynamic repeats")
        assert (
            repeats_sizes[0] == input_sizes[dim]
        ), "repeats must have the same size as input along dim"
        reps = repeats_sizes[0]
    else:
        raise RuntimeError("repeats must be 0-dim or 1-dim tensor")

    final_splits = list()
    r_splits = sym_help._repeat_interleave_split_helper(g, repeats, reps, 0)
    if isinstance(r_splits, torch._C.Value):
        r_splits = [r_splits]
    i_splits = sym_help._repeat_interleave_split_helper(g, input, reps, dim)
    if isinstance(i_splits, torch._C.Value):
        i_splits = [i_splits]
    input_sizes[dim], input_sizes_temp[dim] = -1, 1
    for r_split, i_split in zip(r_splits, i_splits):
        i_split = unsqueeze(g, i_split, dim + 1)
        r_concat = g.op(
            "Concat",
            long_constant(input_sizes_temp[: dim + 1]),
            r_split,
            long_constant(input_sizes_temp[dim + 1 :]),
            axis_i=0,
        )
        i_split = expand(g, i_split, r_concat, None)
        i_split = sym_help._reshape_helper(g, i_split, long_constant(input_sizes), allowzero=0)
        final_splits.append(i_split)
    return g.op("Concat", *final_splits, axis_i=dim)
