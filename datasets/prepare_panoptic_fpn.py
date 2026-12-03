#!/usr/bin/env python3
import functools
import json
import multiprocessing as mp
import numpy as np
import os
import time
from fvcore.common.download import download
from panopticapi.utils import rgb2id
from PIL import Image

from detectron2.data.datasets.builtin_meta import COCO_CATEGORIES


def _process_panoptic_to_semantic(input_panoptic, output_semantic, segments, id_map):
    panoptic = rgb2id(np.asarray(Image.open(input_panoptic), dtype=np.uint32))
    output = np.zeros_like(panoptic, dtype=np.uint8) + 255
    for seg in segments:
        output[panoptic == seg["id"]] = id_map[seg["category_id"]]
    Image.fromarray(output).save(output_semantic)


def separate_coco_semantic_from_panoptic(panoptic_json, panoptic_root, sem_seg_root, categories):
    """
    Writes to `sem_seg_root` the semantic annotation PNG of every COCO-format panoptic PNG in
    `panoptic_root` that `panoptic_json` lists: things are 0, stuff categories 1 and up in the
    order of `categories` (dicts with "id" and "isthing"), unlabeled pixels 255.
    """
    os.makedirs(sem_seg_root, exist_ok=True)

    stuff_ids = [k["id"] for k in categories if k["isthing"] == 0]
    assert len(stuff_ids) <= 254
    id_map = {stuff_id: i + 1 for i, stuff_id in enumerate(stuff_ids)}
    id_map.update({k["id"]: 0 for k in categories if k["isthing"] == 1})
    id_map[0] = 255

    with open(panoptic_json) as f:
        obj = json.load(f)

    pool = mp.Pool(processes=max(mp.cpu_count() // 2, 4))

    print("Start writing to {} ...".format(sem_seg_root))
    start = time.time()
    pool.starmap(
        functools.partial(_process_panoptic_to_semantic, id_map=id_map),
        (
            (
                os.path.join(panoptic_root, anno["file_name"]),
                os.path.join(sem_seg_root, anno["file_name"]),
                anno["segments_info"],
            )
            for anno in obj["annotations"]
        ),
        chunksize=100,
    )
    print("Finished. time: {:.2f}s".format(time.time() - start))


if __name__ == "__main__":
    dataset_dir = os.path.join(os.getenv("DETECTRON2_DATASETS", "datasets"), "coco")
    for s in ["val2017", "train2017"]:
        separate_coco_semantic_from_panoptic(
            os.path.join(dataset_dir, "annotations/panoptic_{}.json".format(s)),
            os.path.join(dataset_dir, "panoptic_{}".format(s)),
            os.path.join(dataset_dir, "panoptic_stuff_{}".format(s)),
            COCO_CATEGORIES,
        )

    # The 100 image subset of val2017 for quick tests: its json, and links to its PNGs.
    dest_dir = os.path.join(dataset_dir, "annotations/")
    URL_PREFIX = "https://dl.fbaipublicfiles.com/detectron2/"
    download(URL_PREFIX + "annotations/coco/panoptic_val2017_100.json", dest_dir)
    with open(os.path.join(dest_dir, "panoptic_val2017_100.json")) as f:
        obj = json.load(f)

    for name in ["panoptic_val2017", "panoptic_stuff_val2017"]:
        dir_full = os.path.join(dataset_dir, name)
        dir_100 = dir_full + "_100"
        print("Creating " + dir_100 + " ...")
        os.makedirs(dir_100, exist_ok=True)
        for img in obj["images"]:
            png = os.path.splitext(img["file_name"])[0] + ".png"
            os.symlink(
                os.path.relpath(os.path.join(dir_full, png), start=dir_100),
                os.path.join(dir_100, png),
            )
