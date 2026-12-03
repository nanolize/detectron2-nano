from dataclasses import dataclass
from typing import Union
import torch

from .chart import _fields_getitem, _fields_to


@dataclass
class DensePoseEmbeddingPredictorOutput:
    """
    Predictions for N instances:
     * embedding: [N, D, H, W], D = MODEL.ROI_DENSEPOSE_HEAD.CSE.EMBED_SIZE
     * coarse_segm: [N, K, H, W], K = MODEL.ROI_DENSEPOSE_HEAD.NUM_COARSE_SEGM_CHANNELS
    """

    embedding: torch.Tensor
    coarse_segm: torch.Tensor

    def __len__(self):
        return self.coarse_segm.size(0)

    def __getitem__(
        self, item: Union[int, slice, torch.BoolTensor]
    ) -> "DensePoseEmbeddingPredictorOutput":
        return _fields_getitem(DensePoseEmbeddingPredictorOutput, self, item)

    def to(self, device: torch.device):
        return _fields_to(DensePoseEmbeddingPredictorOutput, self, device)
