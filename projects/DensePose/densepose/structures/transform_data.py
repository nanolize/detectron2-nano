from typing import BinaryIO, Dict, Union
import torch


def normalized_coords_transform(x0, y0, w, h):
    """
    Function of a point (x, y) that maps the box's top left corner to (-1, -1) and its bottom
    right corner to (1, 1), the coordinates of torch's grid_sample.
    """

    def f(p):
        return (2 * (p[0] - x0) / w - 1, 2 * (p[1] - y0) / h - 1)

    return f


class DensePoseTransformData:
    # label -> label after a horizontal flip
    MASK_LABEL_SYMMETRIES = [0, 1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 14]
    # fmt: off
    POINT_LABEL_SYMMETRIES = [ 0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23]  # noqa
    # fmt: on

    def __init__(self, uv_symmetries: Dict[str, torch.Tensor], device: torch.device):
        self.mask_label_symmetries = DensePoseTransformData.MASK_LABEL_SYMMETRIES
        self.point_label_symmetries = DensePoseTransformData.POINT_LABEL_SYMMETRIES
        self.uv_symmetries = uv_symmetries
        # as in the original, whatever `device` is
        self.device = torch.device("cpu")

    def to(self, device: torch.device, copy: bool = False) -> "DensePoseTransformData":
        """On the same device this is `self`, unless `copy`."""
        if self.device == device and not copy:
            return self
        return DensePoseTransformData(
            {
                key: value.to(device=device, copy=copy)
                for key, value in self.uv_symmetries.items()
            },
            device,
        )

    @staticmethod
    def load(io: Union[str, BinaryIO]):
        """Loads the "U_transforms" and "V_transforms" of a MATLAB file, each as one tensor."""
        import scipy.io

        uv_symmetry_map = scipy.io.loadmat(io)
        uv_symmetry_map_torch = {}
        for key in ["U_transforms", "V_transforms"]:
            map_src = uv_symmetry_map[key]
            uv_symmetry_map_torch[key] = torch.stack(
                [
                    torch.from_numpy(map_src[0, i]).to(dtype=torch.float)
                    for i in range(map_src.shape[1])
                ],
                dim=0,
            )
        return DensePoseTransformData(uv_symmetry_map_torch, device=torch.device("cpu"))
