import logging
import numpy as np
import os
import tempfile
import xml.etree.ElementTree as ET
from collections import OrderedDict, defaultdict
from functools import lru_cache
import torch

from detectron2.data.catalog import MetadataCatalog
from detectron2.utils import comm
from detectron2.utils.file_io import PathManager

from .evaluator import DatasetEvaluator


class PascalVOCDetectionEvaluator(DatasetEvaluator):
    """
    Pascal VOC style AP, after the official Matlab API but not identical to it.
    evaluate() gathers from all ranks and has to be called on each.
    """

    def __init__(self, dataset_name):
        self._dataset_name = dataset_name
        meta = MetadataCatalog.get(dataset_name)

        annotation_dir_local = PathManager.get_local_path(
            os.path.join(meta.dirname, "Annotations/")
        )
        self._anno_file_template = os.path.join(annotation_dir_local, "{}.xml")
        self._image_set_path = os.path.join(meta.dirname, "ImageSets", "Main", meta.split + ".txt")
        self._class_names = meta.thing_classes
        assert meta.year in [2007, 2012], meta.year
        self._is_2007 = meta.year == 2007
        self._cpu_device = torch.device("cpu")
        self._logger = logging.getLogger(__name__)

    def reset(self):
        # class id -> lines "image_id score xmin ymin xmax ymax"
        self._predictions = defaultdict(list)

    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            image_id = input["image_id"]
            instances = output["instances"].to(self._cpu_device)
            boxes = instances.pred_boxes.tensor.numpy()
            scores = instances.scores.tolist()
            classes = instances.pred_classes.tolist()
            for (xmin, ymin, xmax, ymax), score, cls in zip(boxes, scores, classes):
                # back to the 1-based xmin, ymin of the annotations, see load_voc_instances
                self._predictions[cls].append(
                    f"{image_id} {score:.3f} {xmin + 1:.1f} {ymin + 1:.1f} {xmax:.1f} {ymax:.1f}"
                )

    def evaluate(self):
        """Returns {"bbox": {"AP", "AP50", "AP75"}}, on the main process only."""
        all_predictions = comm.gather(self._predictions, dst=0)
        if not comm.is_main_process():
            return
        predictions = defaultdict(list)
        for predictions_per_rank in all_predictions:
            for clsid, lines in predictions_per_rank.items():
                predictions[clsid].extend(lines)
        del all_predictions

        self._logger.info(
            "Evaluating {} using {} metric. "
            "Note that results do not use the official Matlab API.".format(
                self._dataset_name, 2007 if self._is_2007 else 2012
            )
        )

        with tempfile.TemporaryDirectory(prefix="pascal_voc_eval_") as dirname:
            res_file_template = os.path.join(dirname, "{}.txt")

            aps = defaultdict(list)  # IoU threshold in percent -> AP of each class
            for cls_id, cls_name in enumerate(self._class_names):
                with open(res_file_template.format(cls_name), "w") as f:
                    f.write("\n".join(predictions.get(cls_id, [""])))

                for thresh in range(50, 100, 5):
                    rec, prec, ap = voc_eval(
                        res_file_template,
                        self._anno_file_template,
                        self._image_set_path,
                        cls_name,
                        ovthresh=thresh / 100.0,
                        use_07_metric=self._is_2007,
                    )
                    aps[thresh].append(ap * 100)

        mAP = {iou: np.mean(x) for iou, x in aps.items()}
        return OrderedDict(
            bbox={"AP": np.mean(list(mAP.values())), "AP50": mAP[50], "AP75": mAP[75]}
        )


# The evaluation below follows voc_eval.py of py-faster-rcnn
# (https://github.com/rbgirshick/py-faster-rcnn, MIT License, written by Bharath Hariharan).


@lru_cache(maxsize=None)
def parse_rec(filename):
    with PathManager.open(filename) as f:
        tree = ET.parse(f)
    objects = []
    for obj in tree.findall("object"):
        bbox = obj.find("bndbox")
        objects.append(
            {
                "name": obj.find("name").text,
                "pose": obj.find("pose").text,
                "truncated": int(obj.find("truncated").text),
                "difficult": int(obj.find("difficult").text),
                "bbox": [int(bbox.find(x).text) for x in ["xmin", "ymin", "xmax", "ymax"]],
            }
        )
    return objects


def voc_ap(rec, prec, use_07_metric=False):
    """AP of a precision/recall curve: VOC07's 11 point average, or the area under it."""
    if use_07_metric:
        ap = 0.0
        for t in np.arange(0.0, 1.1, 0.1):
            p = np.max(prec[rec >= t]) if np.sum(rec >= t) else 0
            ap = ap + p / 11.0
        return ap

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    # precision envelope: the best precision at this recall or beyond
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])


def voc_eval(detpath, annopath, imagesetfile, classname, ovthresh=0.5, use_07_metric=False):
    """
    Returns (recall, precision, AP) of one class at the IoU threshold `ovthresh`.

    detpath.format(classname) is the file of detections, annopath.format(imagename) the xml
    file of an image, and imagesetfile lists the image names, one per line.
    """
    with PathManager.open(imagesetfile, "r") as f:
        imagenames = [x.strip() for x in f.readlines()]

    # image name -> (boxes of the class, difficult flags, detected flags)
    class_recs = {}
    npos = 0
    for imagename in imagenames:
        objs = [o for o in parse_rec(annopath.format(imagename)) if o["name"] == classname]
        difficult = np.array([o["difficult"] for o in objs]).astype(bool)
        npos = npos + sum(~difficult)
        class_recs[imagename] = (
            np.array([o["bbox"] for o in objs]).astype(float),
            difficult,
            [False] * len(objs),
        )

    with open(detpath.format(classname), "r") as f:
        splitlines = [x.strip().split(" ") for x in f.readlines()]
    image_ids = [x[0] for x in splitlines]
    confidence = np.array([float(x[1]) for x in splitlines])
    BB = np.array([[float(z) for z in x[2:]] for x in splitlines]).reshape(-1, 4)

    order = np.argsort(-confidence)
    tp = np.zeros(len(order))
    fp = np.zeros(len(order))
    for d, k in enumerate(order):
        gt, difficult, detected = class_recs[image_ids[k]]
        bb = BB[k]
        ovmax = -np.inf
        if gt.size > 0:
            # boxes are inclusive pixel indices, hence the +1
            iw = np.maximum(np.minimum(gt[:, 2], bb[2]) - np.maximum(gt[:, 0], bb[0]) + 1.0, 0.0)
            ih = np.maximum(np.minimum(gt[:, 3], bb[3]) - np.maximum(gt[:, 1], bb[1]) + 1.0, 0.0)
            inters = iw * ih
            union = (
                (bb[2] - bb[0] + 1.0) * (bb[3] - bb[1] + 1.0)
                + (gt[:, 2] - gt[:, 0] + 1.0) * (gt[:, 3] - gt[:, 1] + 1.0)
                - inters
            )
            overlaps = inters / union
            jmax = np.argmax(overlaps)
            ovmax = overlaps[jmax]

        if ovmax > ovthresh:
            # Matches of difficult boxes count as neither; a second match of a box is false.
            if not difficult[jmax]:
                if detected[jmax]:
                    fp[d] = 1.0
                else:
                    tp[d] = 1.0
                    detected[jmax] = True
        else:
            fp[d] = 1.0

    fp = np.cumsum(fp)
    tp = np.cumsum(tp)
    rec = tp / float(npos)
    # tp + fp is 0 while only difficult boxes are matched
    prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
    return rec, prec, voc_ap(rec, prec, use_07_metric)
