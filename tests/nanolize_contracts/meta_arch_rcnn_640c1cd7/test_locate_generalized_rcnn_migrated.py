# Stands for tests/test_registry.py::TestLocate::test_basic, written against public names:
# the string form of the class is taken from a saved lazy config instead of a private helper.
import torch
from torch import nn

from detectron2.config import LazyCall, LazyConfig
from detectron2.modeling import Backbone
from detectron2.modeling.meta_arch import GeneralizedRCNN
from detectron2.utils.registry import locate


class PlainBackbone(Backbone):
    def forward(self, x):
        return {"feat": x}


def test_basic(tmp_path):
    obj = GeneralizedRCNN
    filename = str(tmp_path / "model.yaml")
    LazyConfig.save(LazyCall(obj)(pixel_mean=[1.0], pixel_std=[2.0]), filename)
    name = LazyConfig.load(filename)["_target_"]
    assert isinstance(name, str)

    newobj = locate(name)
    assert obj is newobj

    # the located object is the usable model class
    model = newobj(
        backbone=PlainBackbone(),
        proposal_generator=None,
        roi_heads=nn.Identity(),
        pixel_mean=[1.0],
        pixel_std=[2.0],
    )
    assert isinstance(model, GeneralizedRCNN)
    images = model.preprocess_image([{"image": torch.full((1, 2, 3), 5.0)}])
    assert images.tensor.tolist() == [[[[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]]]
