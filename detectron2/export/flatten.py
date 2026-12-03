import collections
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
import torch
from torch import nn

from detectron2.structures.boxes import Boxes
from detectron2.structures.instances import Instances
from detectron2.structures.masks import ROIMasks
from detectron2.utils.registry import _convert_target_to_string, locate

from .torchscript_patch import patch_builtin_len


@dataclass
class Schema:
    """
    `flat, schema = SchemaClass.flatten(obj)` gives the tuple of leaves of a nested object;
    `schema(flat)` builds an object of the same structure from such a tuple.
    """

    @classmethod
    def flatten(cls, obj):
        raise NotImplementedError

    def __call__(self, values):
        raise NotImplementedError

    @staticmethod
    def _concat(values):
        joined = ()
        for v in values:
            assert isinstance(v, tuple), "Flattened results must be a tuple"
            joined += v
        return joined, [len(v) for v in values]

    @staticmethod
    def _split(values, sizes):
        if len(sizes):
            expected_len = sum(sizes)
            assert (
                len(values) == expected_len
            ), f"Values has length {len(values)} but expect length {expected_len}."
        parts = []
        start = 0
        for size in sizes:
            parts.append(values[start : start + size])
            start += size
        return parts


@dataclass
class ListSchema(Schema):
    schemas: List[Schema]  # of the elements
    sizes: List[int]  # number of leaves of each element

    def __call__(self, values):
        parts = self._split(values, self.sizes)
        if len(parts) != len(self.schemas):
            raise ValueError(
                f"Values has length {len(parts)} but schemas " f"has length {len(self.schemas)}!"
            )
        return [schema(part) for schema, part in zip(self.schemas, parts)]

    @classmethod
    def flatten(cls, obj):
        flat = [flatten_to_tuple(x) for x in obj]
        values, sizes = cls._concat([values for values, _ in flat])
        return values, cls([schema for _, schema in flat], sizes)


@dataclass
class TupleSchema(ListSchema):
    def __call__(self, values):
        return tuple(super().__call__(values))


@dataclass
class IdentitySchema(Schema):
    def __call__(self, values):
        return values[0]

    @classmethod
    def flatten(cls, obj):
        return (obj,), cls()


@dataclass
class DictSchema(ListSchema):
    keys: List[str]  # sorted

    def __call__(self, values):
        return dict(zip(self.keys, super().__call__(values)))

    @classmethod
    def flatten(cls, obj):
        if not all(isinstance(k, str) for k in obj.keys()):
            raise KeyError("Only support flattening dictionaries if keys are str.")
        keys = sorted(obj.keys())
        values, schema = ListSchema.flatten([obj[k] for k in keys])
        return values, cls(schema.schemas, schema.sizes, keys)


@dataclass
class InstancesSchema(DictSchema):
    # the leaves of the fields are followed by the image size as a tensor

    def __call__(self, values):
        return Instances(values[-1], **super().__call__(values[:-1]))

    @classmethod
    def flatten(cls, obj):
        values, schema = super().flatten(obj.get_fields())
        size = obj.image_size
        if not isinstance(size, torch.Tensor):
            size = torch.tensor(size)
        return values + (size,), schema


@dataclass
class TensorWrapSchema(Schema):
    """For classes built from one tensor, which they keep as `.tensor`."""

    class_name: str

    def __call__(self, values):
        return locate(self.class_name)(values[0])

    @classmethod
    def flatten(cls, obj):
        return (obj.tensor,), cls(_convert_target_to_string(type(obj)))


def flatten_to_tuple(obj):
    """
    Flattens nested lists, tuples, str-keyed mappings, Instances, Boxes and ROIMasks;
    anything else, strings included, is a leaf. Returns (tuple of leaves, Schema).
    """
    if isinstance(obj, (str, bytes)):
        schema = IdentitySchema
    elif isinstance(obj, list):
        schema = ListSchema
    elif isinstance(obj, tuple):
        schema = TupleSchema
    elif isinstance(obj, collections.abc.Mapping):
        schema = DictSchema
    elif isinstance(obj, Instances):
        schema = InstancesSchema
    elif isinstance(obj, (Boxes, ROIMasks)):
        schema = TensorWrapSchema
    else:
        schema = IdentitySchema
    return schema.flatten(obj)


class TracingAdapter(nn.Module):
    """Makes a model with nested inputs and outputs traceable: forward() works on tensors."""

    # the flattened `inputs` of the constructor: the example inputs for tracing
    flattened_inputs: Tuple[torch.Tensor] = None
    # turns the arguments of forward() back into the structure of `inputs`
    inputs_schema: Schema = None
    # turns the output of forward() back into the model's output; set by the first call
    outputs_schema: Schema = None

    def __init__(
        self,
        model: nn.Module,
        inputs,
        inference_func: Optional[Callable] = None,
        allow_non_tensor: bool = False,
    ):
        """
        inputs: the model's argument, or the tuple of its arguments.
        inference_func: called as inference_func(model, *inputs) instead of the model.
        allow_non_tensor: accept non-tensor inputs and outputs. They become constants of the
            trace: forward() then only takes the inputs given here, and there are no schemas.
        """
        super().__init__()
        if isinstance(model, (nn.parallel.distributed.DistributedDataParallel, nn.DataParallel)):
            model = model.module
        self.model = model
        if not isinstance(inputs, tuple):
            inputs = (inputs,)
        self.inputs = inputs
        self.allow_non_tensor = allow_non_tensor

        if inference_func is None:
            inference_func = lambda model, *inputs: model(*inputs)  # noqa
        self.inference_func = inference_func

        self.flattened_inputs, self.inputs_schema = flatten_to_tuple(inputs)
        tensors = tuple(x for x in self.flattened_inputs if isinstance(x, torch.Tensor))
        if len(tensors) == len(self.flattened_inputs):
            return
        if not allow_non_tensor:
            other = next(x for x in self.flattened_inputs if not isinstance(x, torch.Tensor))
            raise ValueError(
                "Inputs for tracing must only contain tensors. " f"Got a {type(other)} instead."
            )
        self.flattened_inputs = tensors
        self.inputs_schema = None

    def forward(self, *args: torch.Tensor):
        with torch.no_grad(), patch_builtin_len():
            if self.inputs_schema is not None:
                inputs = self.inputs_schema(args)
            else:
                if len(args) != len(self.flattened_inputs) or any(
                    x is not y for x, y in zip(args, self.flattened_inputs)
                ):
                    raise ValueError(
                        "TracingAdapter does not contain valid inputs_schema."
                        " So it cannot generalize to other inputs and must be"
                        " traced with `.flattened_inputs`."
                    )
                inputs = self.inputs

            outputs = self.inference_func(self.model, *inputs)
            flattened, schema = flatten_to_tuple(outputs)
            tensors = tuple(x for x in flattened if isinstance(x, torch.Tensor))
            if len(tensors) == len(flattened):
                if self.outputs_schema is None:
                    self.outputs_schema = schema
                else:
                    assert self.outputs_schema == schema, (
                        "Model should always return outputs with the same "
                        "structure so it can be traced!"
                    )
            elif self.allow_non_tensor:
                flattened = tensors
                self.outputs_schema = None
            else:
                raise ValueError(
                    "Model cannot be traced because some model outputs "
                    "cannot flatten to tensors."
                )
            return flattened

    def _create_wrapper(self, traced_model):
        """Returns a function with the wrapped model's inputs and outputs that runs the trace."""

        def forward(*args):
            flattened_inputs, _ = flatten_to_tuple(args)
            return self.outputs_schema(traced_model(*flattened_inputs))

        return forward
