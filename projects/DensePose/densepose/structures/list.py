import torch

from densepose.structures.data_relative import DensePoseDataRelative


class DensePoseList:
    """The DensePoseDataRelative (or None) of each box of an image."""

    _TORCH_DEVICE_CPU = torch.device("cpu")

    def __init__(self, densepose_datas, boxes_xyxy_abs, image_size_hw, device=_TORCH_DEVICE_CPU):
        assert len(densepose_datas) == len(
            boxes_xyxy_abs
        ), "Attempt to initialize DensePoseList with {} DensePose datas and {} boxes".format(
            len(densepose_datas), len(boxes_xyxy_abs)
        )
        self.densepose_datas = []
        for densepose_data in densepose_datas:
            assert isinstance(densepose_data, DensePoseDataRelative) or densepose_data is None, (
                "Attempt to initialize DensePoseList with DensePose datas "
                "of type {}, expected DensePoseDataRelative".format(type(densepose_data))
            )
            self.densepose_datas.append(
                densepose_data.to(device) if densepose_data is not None else None
            )
        self.boxes_xyxy_abs = boxes_xyxy_abs.to(device)
        self.image_size_hw = image_size_hw
        self.device = device

    def to(self, device):
        if self.device == device:
            return self
        return DensePoseList(self.densepose_datas, self.boxes_xyxy_abs, self.image_size_hw, device)

    def __iter__(self):
        return iter(self.densepose_datas)

    def __len__(self):
        return len(self.densepose_datas)

    def __repr__(self):
        return "{}(num_instances={}, image_width={}, image_height={})".format(
            self.__class__.__name__,
            len(self.densepose_datas),
            self.image_size_hw[1],
            self.image_size_hw[0],
        )

    def __getitem__(self, item):
        """An int gives the data of one box; a slice, a bool mask or indices give a list."""
        if isinstance(item, int):
            return self.densepose_datas[item]
        if isinstance(item, slice):
            densepose_datas = self.densepose_datas[item]
        elif isinstance(item, torch.Tensor) and (item.dtype == torch.bool):
            densepose_datas = [self.densepose_datas[i] for i, x in enumerate(item) if x > 0]
        else:
            densepose_datas = [self.densepose_datas[i] for i in item]
        return DensePoseList(
            densepose_datas, self.boxes_xyxy_abs[item], self.image_size_hw, self.device
        )
