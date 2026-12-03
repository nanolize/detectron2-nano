import atexit
import itertools
import os
import shutil
import tempfile

import numpy as np
from PIL import Image

from detectron2.data import DatasetFromList, DatasetMapper, MapDataset, build_batch_data_loader
from detectron2.data import transforms as T
from detectron2.data.samplers import TrainingSampler
from detectron2.structures import BoxMode

CACHE = {}
NUM_IMAGES = 16


def image_dicts():
    if "dicts" not in CACHE:
        folder = tempfile.mkdtemp(prefix="nl_bench_data_")
        atexit.register(shutil.rmtree, folder, True)
        rng = np.random.RandomState(0)
        dicts = []
        for i in range(NUM_IMAGES):
            height, width = (64, 96) if i % 2 == 0 else (96, 64)
            path = os.path.join(folder, "img%02d.png" % i)
            Image.fromarray(rng.randint(0, 255, (height, width, 3), dtype=np.uint8)).save(path)
            annotations = [
                {
                    "bbox": [4.0 + k, 6.0 + k, 30.0, 40.0],
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "category_id": k,
                    "iscrowd": 0,
                }
                for k in range(4)
            ]
            dicts.append(
                {
                    "file_name": path,
                    "image_id": i,
                    "height": height,
                    "width": width,
                    "annotations": annotations,
                }
            )
        CACHE["dicts"] = dicts
    return CACHE["dicts"]


def pipeline():
    dataset = DatasetFromList(image_dicts(), copy=False, serialize=True)
    mapper = DatasetMapper(
        is_train=True,
        augmentations=[T.ResizeShortestEdge((80,), 160, "choice"), T.RandomFlip()],
        image_format="BGR",
    )
    sampler = TrainingSampler(len(dataset), seed=0)
    return dataset, mapper, sampler


def setup_loader_two_workers():
    np.random.seed(0)
    return pipeline()


def bench_loader_two_workers(data):
    """Build a training data loader with two worker processes over 16 small images
    (64x96) and read 12 batches of 4 mapped images from it."""
    dataset, mapper, sampler = data
    loader = build_batch_data_loader(MapDataset(dataset, mapper), sampler, 4, num_workers=2)
    iterator = iter(loader)
    for _ in range(12):
        next(iterator)
    del iterator


def setup_pipeline_parts():
    np.random.seed(0)
    return pipeline()


def bench_pipeline_parts(data):
    """Read 200 raw samples from a list dataset of 16 small images, map 60 of them
    (read, resize, flip, annotations) in one process, and read 15 batches of 4
    from a loader without worker processes."""
    dataset, mapper, sampler = data
    for k in itertools.islice(sampler, 200):
        dataset[k]
    for k in itertools.islice(sampler, 60):
        mapper(dataset[k])
    loader = build_batch_data_loader(MapDataset(dataset, mapper), sampler, 4, num_workers=0)
    iterator = iter(loader)
    for _ in range(15):
        next(iterator)
