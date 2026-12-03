from dataclasses import make_dataclass
from functools import lru_cache
from typing import Optional
import torch

from .chart import _slice, _to_device


def _with_confidences(BasePredictorOutput: type, names) -> type:
    """
    A dataclass named after the base one plus "WithConfidences", derived from it, with an
    optional tensor field (default None) for each of `names`. Its `__getitem__` and `to`
    extend the base class's to these fields.
    """
    PredictorOutput = make_dataclass(
        BasePredictorOutput.__name__ + "WithConfidences",
        fields=[(name, Optional[torch.Tensor], None) for name in names],
        bases=(BasePredictorOutput,),
    )

    def getitem(self, item):
        base_output = super(PredictorOutput, self).__getitem__(item)
        return type(self)(
            **base_output.__dict__, **{name: _slice(getattr(self, name), item) for name in names}
        )

    def to(self, device: torch.device):
        base_output = super(PredictorOutput, self).to(device)
        return type(self)(
            **base_output.__dict__,
            **{name: _to_device(getattr(self, name), device) for name in names},
        )

    PredictorOutput.__getitem__ = getitem
    PredictorOutput.to = to
    return PredictorOutput


@lru_cache(maxsize=None)
def decorate_predictor_output_class_with_confidences(BasePredictorOutput: type) -> type:
    """
    Adds the confidences of Neverova et al., "Correlated Uncertainty for Learning Dense
    Correspondences from Noisy Labels" (NIPS 2019) and Sanakoyeu et al., "Transferring Dense
    Pose to Proximal Animal Classes" (CVPR 2020) to a predictor output dataclass.
    """
    return _with_confidences(
        BasePredictorOutput,
        [
            "sigma_1",
            "sigma_2",
            "kappa_u",
            "kappa_v",
            "fine_segm_confidence",
            "coarse_segm_confidence",
        ],
    )
