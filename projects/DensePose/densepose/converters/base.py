# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Any, Tuple, Type
import torch

IntTupleBox = Tuple[int, int, int, int]


class BaseConverter:
    """
    Subclasses define their own `registry` dict and `dst_type`; a converter
    registered for a type also serves the subclasses of that type.
    """

    @classmethod
    def register(cls, from_type: Type, converter: Any = None):
        if converter is not None:
            cls.registry[from_type] = converter

        def decorator(converter: Any) -> Any:
            cls.registry[from_type] = converter
            return converter

        return decorator

    @classmethod
    def _lookup_converter(cls, from_type: Type) -> Any:
        if from_type in cls.registry:
            return cls.registry[from_type]
        for base in from_type.__bases__:
            converter = cls._lookup_converter(base)
            if converter is not None:
                cls.registry[from_type] = converter
                return converter
        return None

    @classmethod
    def convert(cls, instance: Any, *args, **kwargs):
        converter = cls._lookup_converter(type(instance))
        if converter is None:
            dst = "itself" if cls.dst_type is None else cls.dst_type
            raise KeyError(f"Could not find converter from {type(instance)} to {dst}")
        return converter(instance, *args, **kwargs)


def make_int_box(box: torch.Tensor) -> IntTupleBox:
    x, y, w, h = box.long().tolist()
    return x, y, w, h
