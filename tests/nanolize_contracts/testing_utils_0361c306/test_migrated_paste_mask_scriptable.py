# Stands for tests/layers/test_mask_ops.py::TestMaskCropPaste::test_paste_mask_scriptable,
# without the names of its file that the external contract does not list.
import unittest
import torch

from detectron2.layers.mask_ops import paste_masks_in_image
from detectron2.structures import Boxes
from detectron2.utils.testing import random_boxes


class TestMaskCropPaste(unittest.TestCase):
    def test_paste_mask_scriptable(self):
        scripted_f = torch.jit.script(paste_masks_in_image)
        N = 10
        masks = torch.rand(N, 28, 28)
        boxes = Boxes(random_boxes(N, 100)).tensor
        image_shape = (150, 150)

        out = paste_masks_in_image(masks, boxes, image_shape)
        scripted_out = scripted_f(masks, boxes, image_shape)
        self.assertTrue(torch.equal(out, scripted_out))
