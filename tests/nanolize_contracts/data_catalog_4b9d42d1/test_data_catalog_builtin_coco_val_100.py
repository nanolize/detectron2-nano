"""The catalog lookup that tests/layers/test_mask_ops.py::TestMaskCropPaste starts from.

Its test_crop_paste_consistency reads the annotation file that the metadata of
"coco_2017_val_100" names. The file is no part of the repository, so what is checked here is
the lookup alone: the metadata is in the catalog without a registration by the caller, and
names the annotation file of the 100 validation images.
"""

from detectron2.data import DatasetCatalog, Metadata, MetadataCatalog

NAME = "coco_2017_val_100"


def test_metadata_of_coco_2017_val_100_names_its_annotation_file():
    meta = MetadataCatalog.get(NAME)
    assert isinstance(meta, Metadata)
    assert meta.name == NAME
    json_file = meta.json_file
    assert isinstance(json_file, str)
    assert json_file.endswith("coco/annotations/instances_val2017_100.json")
    assert meta.get("json_file") == json_file
    assert meta.as_dict()["json_file"] == json_file


def test_coco_2017_val_100_is_listed_once_in_both_catalogs():
    assert MetadataCatalog.list().count(NAME) == 1
    assert DatasetCatalog.list().count(NAME) == 1
    # a lookup of a known name adds nothing to the catalog
    before = MetadataCatalog.list()
    MetadataCatalog.get(NAME)
    assert MetadataCatalog.list() == before
