# Copyright (c) Facebook, Inc. and its affiliates.
import torch


class ImageResizeTransform:
    """Scales NCHW images, keeping the aspect ratio, to fit the min / max side sizes; output is float32."""

    def __init__(self, min_size: int = 800, max_size: int = 1333):
        self.min_size = min_size
        self.max_size = max_size

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        images = images.float()
        h, w = images.shape[-2:]
        scale = min(self.min_size / min(h, w), self.max_size / max(h, w))
        return torch.nn.functional.interpolate(
            images, scale_factor=scale, mode="bilinear", align_corners=False
        )
