# Copyright (c) Facebook, Inc. and its affiliates.
import logging
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Union
import torch
from torch.utils.data.dataset import Dataset

from detectron2.data.detection_utils import read_image

ImageTransform = Callable[[torch.Tensor], torch.Tensor]


class ImageListDataset(Dataset):
    _EMPTY_IMAGE = torch.empty((0, 3, 1, 1))

    def __init__(
        self,
        image_list: List[str],
        category_list: Union[str, List[str], None] = None,
        transform: Optional[ImageTransform] = None,
    ):
        """A `category_list` that is no list is the category of every image."""
        if type(category_list) is not list:
            category_list = [category_list] * len(image_list)
        assert len(image_list) == len(
            category_list
        ), "length of image and category lists must be equal"
        self.category_list = category_list
        self.image_list = image_list
        self.transform = transform

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Returns "images" (BGR float tensor [1, 3, H, W]) and "categories"; both empty if unreadable."""
        categories = [self.category_list[idx]]
        fpath = self.image_list[idx]
        try:
            image = torch.from_numpy(np.ascontiguousarray(read_image(fpath, format="BGR")))
            image = image.permute(2, 0, 1).unsqueeze(0).float()
            if self.transform is not None:
                image = self.transform(image)
            return {"images": image, "categories": categories}
        except (OSError, RuntimeError) as e:
            logging.getLogger(__name__).warning(
                f"Error opening image file container {fpath}: {e}"
            )
        return {"images": self._EMPTY_IMAGE, "categories": []}

    def __len__(self):
        return len(self.image_list)
