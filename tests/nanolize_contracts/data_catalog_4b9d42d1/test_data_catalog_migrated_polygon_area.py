"""Stands for tests/layers/test_mask_ops.py::TestMaskCropPaste::test_polygon_area.

The original's setUp looks the annotation file of "coco_2017_val_100" up in MetadataCatalog
and loads it; the test itself reads nothing of that file, so the lookup is kept and the
loading is not.
"""

from detectron2.data import MetadataCatalog
from detectron2.structures import PolygonMasks


def test_polygon_area():
    json_file = MetadataCatalog.get("coco_2017_val_100").json_file
    assert json_file

    # Draw polygon boxes
    for d in [5.0, 10.0, 1000.0]:
        polygon = PolygonMasks([[[0, 0, 0, d, d, d, d, 0]]])
        area = polygon.area()[0]
        target = d**2
        assert area == target

    # Draw polygon triangles
    for d in [5.0, 10.0, 1000.0]:
        polygon = PolygonMasks([[[0, 0, 0, d, d, d]]])
        area = polygon.area()[0]
        target = d**2 / 2
        assert area == target
