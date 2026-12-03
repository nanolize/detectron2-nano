"""What PointSupDatasetMapper shows for training records that carry annotations."""
import os
import sys

import numpy as np
from PIL import Image


def find_project_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    for start in (here, os.getcwd()):
        cur = start
        while True:
            cand = os.path.join(cur, "projects", "PointSup")
            if os.path.isdir(cand):
                return cand
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    raise RuntimeError("projects/PointSup not found")


PROJECT_DIR = find_project_dir()
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from point_sup.dataset_mapper import PointSupDatasetMapper  # noqa: E402


def make_record(tmp_path, iscrowd):
    pixels = (np.arange(4 * 6 * 3) * 3 % 256).astype("uint8").reshape(4, 6, 3)
    path = str(tmp_path / "img.png")
    Image.fromarray(pixels).save(path)
    return {
        "file_name": path,
        "height": 4,
        "width": 6,
        "image_id": 17,
        "annotations": [
            {
                "bbox": [1, 1, 3, 2],
                "bbox_mode": 1,
                "category_id": 2,
                "iscrowd": iscrowd,
                "point_coords": [[1, 1], [3, 2]],
                "point_labels": [1, 0],
            }
        ],
    }


def summarize(out):
    return {
        "keys": sorted(out),
        "image_shape": list(out["image"].shape),
        "has_instances": "instances" in out,
    }


def scenario_training_record_with_point_annotations(tmp_path):
    mapper = PointSupDatasetMapper(True, augmentations=[], image_format="RGB")
    return summarize(mapper(make_record(tmp_path, 0)))


def scenario_training_record_with_only_crowd_annotations(tmp_path):
    mapper = PointSupDatasetMapper(True, augmentations=[], image_format="RGB")
    return summarize(mapper(make_record(tmp_path, 1)))


def scenario_inference_record_with_point_annotations(tmp_path):
    mapper = PointSupDatasetMapper(False, augmentations=[], image_format="RGB", sample_points=2)
    return summarize(mapper(make_record(tmp_path, 0)))
