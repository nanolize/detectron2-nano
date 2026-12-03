#!/usr/bin/env python
import argparse
import json
import numpy as np
import os
from collections import defaultdict
import cv2
import tqdm

from detectron2.data.catalog import DatasetCatalog, MetadataCatalog
from detectron2.structures.boxes import Boxes, BoxMode
from detectron2.structures.instances import Instances
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import setup_logger
from detectron2.utils.visualizer import Visualizer


def create_instances(predictions, image_size):
    """The COCO-format results of one image that score above args.conf_threshold."""
    scores = np.asarray([x["score"] for x in predictions])
    chosen = (scores > args.conf_threshold).nonzero()[0]
    boxes = np.asarray([predictions[i]["bbox"] for i in chosen]).reshape(-1, 4)

    ret = Instances(image_size)
    ret.scores = scores[chosen]
    ret.pred_boxes = Boxes(BoxMode.convert(boxes, BoxMode.XYWH_ABS, BoxMode.XYXY_ABS))
    ret.pred_classes = np.asarray(
        [dataset_id_map(predictions[i]["category_id"]) for i in chosen]
    )
    try:
        ret.pred_masks = [predictions[i]["segmentation"] for i in chosen]
    except KeyError:
        pass
    return ret


def main() -> None:
    global args, dataset_id_map
    parser = argparse.ArgumentParser(
        description="A script that visualizes the json predictions from COCO or LVIS dataset."
    )
    parser.add_argument("--input", required=True, help="JSON file produced by the model")
    parser.add_argument("--output", required=True, help="output directory")
    parser.add_argument("--dataset", help="name of the dataset", default="coco_2017_val")
    parser.add_argument("--conf-threshold", default=0.5, type=float, help="confidence threshold")
    args = parser.parse_args()

    setup_logger()

    with PathManager.open(args.input, "r") as f:
        predictions = json.load(f)
    pred_by_image = defaultdict(list)
    for p in predictions:
        pred_by_image[p["image_id"]].append(p)

    dicts = list(DatasetCatalog.get(args.dataset))
    metadata = MetadataCatalog.get(args.dataset)
    if hasattr(metadata, "thing_dataset_id_to_contiguous_id"):

        def dataset_id_map(ds_id):
            return metadata.thing_dataset_id_to_contiguous_id[ds_id]

    elif "lvis" in args.dataset:
        # LVIS category ids are the contiguous ids plus one

        def dataset_id_map(ds_id):
            return ds_id - 1

    else:
        raise ValueError("Unsupported dataset: {}".format(args.dataset))

    os.makedirs(args.output, exist_ok=True)

    for dic in tqdm.tqdm(dicts):
        img = cv2.imread(dic["file_name"], cv2.IMREAD_COLOR)[:, :, ::-1]
        instances = create_instances(pred_by_image[dic["image_id"]], img.shape[:2])
        vis_pred = Visualizer(img, metadata).draw_instance_predictions(instances).get_image()
        vis_gt = Visualizer(img, metadata).draw_dataset_dict(dic).get_image()
        # predictions on the left, ground truth on the right
        concat = np.concatenate((vis_pred, vis_gt), axis=1)
        basename = os.path.basename(dic["file_name"])
        cv2.imwrite(os.path.join(args.output, basename), concat[:, :, ::-1])


if __name__ == "__main__":
    main()  # pragma: no cover
