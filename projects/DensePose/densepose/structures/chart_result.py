from dataclasses import dataclass
from typing import Optional, Tuple
import torch

from .chart import _fields_to


@dataclass
class DensePoseChartResult:
    """
    Chart-based results for a detection box of size (H, W):
     * labels: long tensor [H, W], the chart label of each pixel
     * uv: float tensor [2, H, W], the chart coordinates U and V in [0, 1]
    """

    labels: torch.Tensor
    uv: torch.Tensor

    def to(self, device: torch.device):
        return _fields_to(DensePoseChartResult, self, device)


@dataclass
class DensePoseChartResultWithConfidences:
    """DensePoseChartResult with a float tensor [H, W] for each kind of confidence."""

    labels: torch.Tensor
    uv: torch.Tensor
    sigma_1: Optional[torch.Tensor] = None
    sigma_2: Optional[torch.Tensor] = None
    kappa_u: Optional[torch.Tensor] = None
    kappa_v: Optional[torch.Tensor] = None
    fine_segm_confidence: Optional[torch.Tensor] = None
    coarse_segm_confidence: Optional[torch.Tensor] = None

    def to(self, device: torch.device):
        return _fields_to(DensePoseChartResultWithConfidences, self, device)


@dataclass
class DensePoseChartResultQuantized:
    """Chart-based results in one uint8 tensor [3, H, W]: the labels, U * 255 and V * 255."""

    labels_uv_uint8: torch.Tensor

    def to(self, device: torch.device):
        return _fields_to(DensePoseChartResultQuantized, self, device)


@dataclass
class DensePoseChartResultCompressed:
    """
    Quantized chart-based results as a PNG image with 3 channels:
     * shape_chw: shape of the quantized tensor
     * labels_uv_str: the PNG file, Base64 encoded
    """

    shape_chw: Tuple[int, int, int]
    labels_uv_str: str


def quantize_densepose_chart_result(result: DensePoseChartResult) -> DensePoseChartResultQuantized:
    h, w = result.labels.shape
    labels_uv_uint8 = torch.zeros([3, h, w], dtype=torch.uint8, device=result.labels.device)
    labels_uv_uint8[0] = result.labels
    labels_uv_uint8[1:] = (result.uv * 255).clamp(0, 255).byte()
    return DensePoseChartResultQuantized(labels_uv_uint8=labels_uv_uint8)


def compress_quantized_densepose_chart_result(
    result: DensePoseChartResultQuantized,
) -> DensePoseChartResultCompressed:
    import base64
    import numpy as np
    from io import BytesIO
    from PIL import Image

    labels_uv_chw = result.labels_uv_uint8.cpu().numpy()
    fstream = BytesIO()
    Image.fromarray(np.moveaxis(labels_uv_chw, 0, -1)).save(fstream, format="png", optimize=True)
    return DensePoseChartResultCompressed(
        labels_uv_str=base64.encodebytes(fstream.getvalue()).decode(),
        shape_chw=labels_uv_chw.shape,
    )


def decompress_compressed_densepose_chart_result(
    result: DensePoseChartResultCompressed,
) -> DensePoseChartResultQuantized:
    import base64
    import numpy as np
    from io import BytesIO
    from PIL import Image

    im = Image.open(BytesIO(base64.decodebytes(result.labels_uv_str.encode())))
    labels_uv_chw = np.moveaxis(np.array(im, dtype=np.uint8), -1, 0)
    return DensePoseChartResultQuantized(
        labels_uv_uint8=torch.from_numpy(labels_uv_chw.reshape(result.shape_chw))
    )
