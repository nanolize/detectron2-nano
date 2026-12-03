# Copyright (c) Facebook, Inc. and its affiliates.
from dataclasses import fields
from typing import Any
import torch

from .base import BaseConverter


class HFlipConverter(BaseConverter):
    registry = {}
    dst_type = None

    @classmethod
    def convert(cls, predictor_outputs: Any, transform_data: Any, *args, **kwargs):
        return super().convert(predictor_outputs, transform_data, *args, **kwargs)


def densepose_chart_predictor_output_hflip(densepose_predictor_output, transform_data):
    """Also replaces the tensor fields of the input object by flipped ones."""
    out = densepose_predictor_output
    if len(out) == 0:
        return out
    for field in fields(out):
        value = getattr(out, field.name)
        if isinstance(value, torch.Tensor):
            setattr(out, field.name, value.flip(3))

    n, c, h, w = out.u.shape
    u_idx = (out.u[:, 1:].clamp(0, 1) * 255).long()
    v_idx = (out.v[:, 1:].clamp(0, 1) * 255).long()
    part_idx = torch.arange(c - 1, device=out.u.device)[None, :, None, None].expand(n, c - 1, h, w)
    symmetries = transform_data.uv_symmetries
    out.u[:, 1:] = symmetries["U_transforms"][part_idx, v_idx, u_idx]
    out.v[:, 1:] = symmetries["V_transforms"][part_idx, v_idx, u_idx]
    for name in ("fine_segm", "u", "v"):
        setattr(out, name, getattr(out, name)[:, transform_data.point_label_symmetries])
    if out.coarse_segm.shape[1] > 2:
        out.coarse_segm = out.coarse_segm[:, transform_data.mask_label_symmetries]
    return type(out)(**{field.name: getattr(out, field.name) for field in fields(out)})
