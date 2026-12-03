from functools import lru_cache

from .chart_confidence import _with_confidences


@lru_cache(maxsize=None)
def decorate_cse_predictor_output_class_with_confidences(BasePredictorOutput: type) -> type:
    """Adds the coarse segmentation confidence to a predictor output dataclass."""
    return _with_confidences(BasePredictorOutput, ["coarse_segm_confidence"])
