#!/usr/bin/env python3
import numpy as np
import os
from pathlib import Path
import tqdm
from PIL import Image


def convert(input, output):
    img = np.asarray(Image.open(input))
    assert img.dtype == np.uint8
    # Labels move down by one; 0 (ignore) wraps around to 255.
    Image.fromarray(img - 1).save(output)


if __name__ == "__main__":
    dataset_dir = Path(os.getenv("DETECTRON2_DATASETS", "datasets")) / "ADEChallengeData2016"
    for name in ["training", "validation"]:
        output_dir = dataset_dir / "annotations_detectron2" / name
        output_dir.mkdir(parents=True, exist_ok=True)
        for file in tqdm.tqdm(list((dataset_dir / "annotations" / name).iterdir())):
            convert(file, output_dir / file.name)
