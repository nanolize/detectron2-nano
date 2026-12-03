# Stands for tests/test_registry.py::TestLocate::test_compress_target.
#
# The original reads the private helper that turns a target into its string;
# a user sees that string as the ``_target_`` that LazyConfig.save writes for
# a LazyCall of the class.
import yaml

from detectron2.config import LazyCall, LazyConfig
from detectron2.utils.registry import locate


def test_compress_target(tmp_path):
    from detectron2.data.transforms import RandomCrop

    filename = str(tmp_path / "cfg.yaml")
    LazyConfig.save(LazyCall(RandomCrop)(crop_type="absolute", crop_size=[2, 3]), filename)
    with open(filename, "r", encoding="utf-8", newline="") as f:
        saved = yaml.safe_load(f.read())

    name = saved["_target_"]
    # name shouldn't contain 'augmentation_impl'
    assert name == "detectron2.data.transforms.RandomCrop"
    located = locate(name)
    assert RandomCrop is located
    # the located name is the working augmentation class
    assert located("absolute", (2, 3)).get_crop_size((10, 10)) == (2, 3)
