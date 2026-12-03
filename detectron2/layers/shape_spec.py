from dataclasses import dataclass
from typing import Optional


@dataclass
class ShapeSpec:
    """Shape of a feature tensor, passed between modules in place of shape inference."""

    channels: Optional[int] = None
    height: Optional[int] = None
    width: Optional[int] = None
    stride: Optional[int] = None
