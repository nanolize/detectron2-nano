from dataclasses import dataclass
from typing import Union
import torch


def _slice(data, item):
    """`data[item]` that keeps the leading dimension for an int `item`; None stays None."""
    if data is None:
        return None
    return data[item].unsqueeze(0) if isinstance(item, int) else data[item]


def _to_device(data, device):
    return data.to(device) if isinstance(data, torch.Tensor) else data


def _fields_to(cls, obj, device):
    """An instance of the dataclass `cls` with those fields of `obj`, on `device`."""
    return cls(*[_to_device(getattr(obj, name), device) for name in cls.__dataclass_fields__])


def _fields_getitem(cls, obj, item):
    """As _fields_to, with the fields indexed by `item`; an int keeps the leading dimension."""
    values = [getattr(obj, name)[item] for name in cls.__dataclass_fields__]
    if isinstance(item, int):
        values = [value.unsqueeze(0) for value in values]
    return cls(*values)


@dataclass
class DensePoseChartPredictorOutput:
    """
    Predictions for N instances at a resolution of Hout x Wout:
     * coarse_segm: [N, K, Hout, Wout], K = 2 (foreground / background) or 15 (14 body
       parts / background)
     * fine_segm, u, v: [N, C, Hout, Wout], C = 25 (24 fine body parts / background)
    """

    coarse_segm: torch.Tensor
    fine_segm: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor

    def __len__(self):
        return self.coarse_segm.size(0)

    def __getitem__(
        self, item: Union[int, slice, torch.BoolTensor]
    ) -> "DensePoseChartPredictorOutput":
        return _fields_getitem(DensePoseChartPredictorOutput, self, item)

    def to(self, device: torch.device):
        return _fields_to(DensePoseChartPredictorOutput, self, device)
