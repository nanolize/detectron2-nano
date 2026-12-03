from torch import nn
from torchvision.ops import roi_align


class ROIAlign(nn.Module):
    def __init__(self, output_size, spatial_scale, sampling_ratio, aligned=True):
        """
        Args:
            output_size (tuple): h, w
            spatial_scale (float): factor that scales the input boxes
            sampling_ratio (int): input samples per output sample; 0 samples densely.
            aligned (bool): True (unlike torchvision's default) shifts the scaled box by -0.5,
                so that pixel i is sampled at the coordinate i + 0.5. False is the legacy
                Detectron behavior.
        """
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio
        self.aligned = aligned

        from torchvision import __version__

        version = tuple(int(x) for x in __version__.split(".")[:2])
        assert version >= (0, 7), "Require torchvision >= 0.7"

    def forward(self, input, rois):
        """rois: Bx5 boxes: the index into the N images of `input` (NCHW), then xyxy."""
        assert rois.dim() == 2 and rois.size(1) == 5
        if input.is_quantized:
            input = input.dequantize()
        return roi_align(
            input,
            rois.to(dtype=input.dtype),
            self.output_size,
            self.spatial_scale,
            self.sampling_ratio,
            self.aligned,
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(output_size={self.output_size}, "
            f"spatial_scale={self.spatial_scale}, sampling_ratio={self.sampling_ratio}, "
            f"aligned={self.aligned})"
        )
