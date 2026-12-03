import itertools
import json
import logging
import numpy as np
import os
from collections import OrderedDict
from typing import Optional, Union
import pycocotools.mask as mask_util
import torch
from PIL import Image

from detectron2.data.catalog import DatasetCatalog, MetadataCatalog
from detectron2.utils.comm import all_gather, is_main_process, synchronize
from detectron2.utils.file_io import PathManager

from .evaluator import DatasetEvaluator

_CV2_IMPORTED = True
try:
    import cv2  # noqa
except ImportError:
    # OpenCV is optional
    _CV2_IMPORTED = False


def load_image_into_numpy_array(
    filename: str,
    dtype: Optional[Union[np.dtype, str]] = None,
) -> np.ndarray:
    with PathManager.open(filename, "rb") as f:
        array = np.asarray(Image.open(f), dtype=dtype)
    return array


class SemSegEvaluator(DatasetEvaluator):
    def __init__(
        self,
        dataset_name,
        distributed=True,
        output_dir=None,
        *,
        sem_seg_loading_fn=load_image_into_numpy_array,
        num_classes=None,
        ignore_label=None,
    ):
        """
        Args:
            distributed: evaluate the predictions of all ranks, in the main process.
            sem_seg_loading_fn: (file name, dtype=) -> ground truth array.
        """
        self._logger = logging.getLogger(__name__)
        if num_classes is not None:
            self._logger.warning(
                "SemSegEvaluator(num_classes) is deprecated! It should be obtained from metadata."
            )
        if ignore_label is not None:
            self._logger.warning(
                "SemSegEvaluator(ignore_label) is deprecated! It should be obtained from metadata."
            )
        self._dataset_name = dataset_name
        self._distributed = distributed
        self._output_dir = output_dir

        self._cpu_device = torch.device("cpu")

        self.input_file_to_gt_file = {
            dataset_record["file_name"]: dataset_record["sem_seg_file_name"]
            for dataset_record in DatasetCatalog.get(dataset_name)
        }

        meta = MetadataCatalog.get(dataset_name)
        try:
            c2d = meta.stuff_dataset_id_to_contiguous_id
            self._contiguous_id_to_dataset_id = {v: k for k, v in c2d.items()}
        except AttributeError:
            self._contiguous_id_to_dataset_id = None
        self._class_names = meta.stuff_classes
        self.sem_seg_loading_fn = sem_seg_loading_fn
        self._num_classes = len(meta.stuff_classes)
        if num_classes is not None:
            assert self._num_classes == num_classes, f"{self._num_classes} != {num_classes}"
        self._ignore_label = ignore_label if ignore_label is not None else meta.ignore_label

        # Boundaries are eroded with cv2 on uint8 masks.
        self._compute_boundary_iou = True
        indent = "\n" + " " * 16
        if not _CV2_IMPORTED:
            self._compute_boundary_iou = False
            self._logger.warning(
                "Boundary IoU calculation requires OpenCV. B-IoU metrics are"
                f"{indent}not going to be computed because OpenCV is not available to import."
            )
        max_classes = np.iinfo(np.uint8).max
        if self._num_classes >= max_classes:
            self._compute_boundary_iou = False
            self._logger.warning(
                "SemSegEvaluator(num_classes) is more than supported value for Boundary IoU"
                f"{indent}calculation! B-IoU metrics are not going to be computed. Max allowed value"
                f"{indent}(exclusive) for num_classes for calculating Boundary IoU is."
                f"{indent}{max_classes} The number of classes of dataset {self._dataset_name} is"
                f"{indent}{self._num_classes}"
            )

    def reset(self):
        # [prediction, ground truth]; the last index stands for the ignored label
        shape = (self._num_classes + 1, self._num_classes + 1)
        self._conf_matrix = np.zeros(shape, dtype=np.int64)
        self._b_conf_matrix = np.zeros(shape, dtype=np.int64)
        self._predictions = []

    def _confusion(self, pred, gt):
        return np.bincount(
            (self._num_classes + 1) * pred.reshape(-1) + gt.reshape(-1),
            minlength=self._conf_matrix.size,
        ).reshape(self._conf_matrix.shape)

    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            output = output["sem_seg"].argmax(dim=0).to(self._cpu_device)
            pred = np.array(output, dtype=int)
            gt_filename = self.input_file_to_gt_file[input["file_name"]]
            gt = self.sem_seg_loading_fn(gt_filename, dtype=int)

            gt[gt == self._ignore_label] = self._num_classes

            self._conf_matrix += self._confusion(pred, gt)

            if self._compute_boundary_iou:
                self._b_conf_matrix += self._confusion(
                    self._mask_to_boundary(pred.astype(np.uint8)),
                    self._mask_to_boundary(gt.astype(np.uint8)),
                )

            self._predictions.extend(self.encode_json_sem_seg(pred, input["file_name"]))

    def evaluate(self):
        """Metrics are in percent; fwIoU weights classes by frequency, pACC is pixel accuracy."""
        if self._distributed:
            synchronize()
            conf_matrix_list = all_gather(self._conf_matrix)
            b_conf_matrix_list = all_gather(self._b_conf_matrix)
            self._predictions = list(itertools.chain(*all_gather(self._predictions)))
            if not is_main_process():
                return

            self._conf_matrix = sum(conf_matrix_list, np.zeros_like(self._conf_matrix))
            self._b_conf_matrix = sum(b_conf_matrix_list, np.zeros_like(self._b_conf_matrix))

        if self._output_dir:
            PathManager.mkdirs(self._output_dir)
            file_path = os.path.join(self._output_dir, "sem_seg_predictions.json")
            with PathManager.open(file_path, "w") as f:
                f.write(json.dumps(self._predictions))

        def counts(conf_matrix):
            tp = conf_matrix.diagonal()[:-1].astype(float)
            pos_gt = np.sum(conf_matrix[:-1, :-1], axis=0).astype(float)
            pos_pred = np.sum(conf_matrix[:-1, :-1], axis=1).astype(float)
            return tp, pos_gt, pos_gt + pos_pred - tp

        def ratio(numerator, denominator, valid):
            out = np.full(self._num_classes, np.nan, dtype=float)
            out[valid] = numerator[valid] / denominator[valid]
            return out

        tp, pos_gt, union = counts(self._conf_matrix)
        class_weights = pos_gt / np.sum(pos_gt)
        acc_valid = pos_gt > 0
        acc = ratio(tp, pos_gt, acc_valid)
        iou_valid = np.logical_and(acc_valid, union > 0)
        iou = ratio(tp, union, iou_valid)

        if self._compute_boundary_iou:
            b_tp, _, b_union = counts(self._b_conf_matrix)
            b_iou = ratio(b_tp, b_union, b_union > 0)

        res = {}
        res["mIoU"] = 100 * (np.sum(iou[iou_valid]) / np.sum(iou_valid))
        res["fwIoU"] = 100 * np.sum(iou[iou_valid] * class_weights[iou_valid])
        for i, name in enumerate(self._class_names):
            res[f"IoU-{name}"] = 100 * iou[i]
            if self._compute_boundary_iou:
                res[f"BoundaryIoU-{name}"] = 100 * b_iou[i]
                res[f"min(IoU, B-Iou)-{name}"] = 100 * min(iou[i], b_iou[i])
        res["mACC"] = 100 * (np.sum(acc[acc_valid]) / np.sum(acc_valid))
        res["pACC"] = 100 * (np.sum(tp) / np.sum(pos_gt))
        for i, name in enumerate(self._class_names):
            res[f"ACC-{name}"] = 100 * acc[i]

        if self._output_dir:
            file_path = os.path.join(self._output_dir, "sem_seg_evaluation.pth")
            with PathManager.open(file_path, "wb") as f:
                torch.save(res, f)
        results = OrderedDict({"sem_seg": res})
        self._logger.info(results)
        return results

    def encode_json_sem_seg(self, sem_seg, input_file_name):
        """One COCO stuff result (http://cocodataset.org/#format-results) per label."""
        json_list = []
        for label in np.unique(sem_seg):
            if self._contiguous_id_to_dataset_id is not None:
                assert (
                    label in self._contiguous_id_to_dataset_id
                ), "Label {} is not in the metadata info for {}".format(label, self._dataset_name)
                dataset_id = self._contiguous_id_to_dataset_id[label]
            else:
                dataset_id = int(label)
            mask = (sem_seg == label).astype(np.uint8)
            mask_rle = mask_util.encode(np.array(mask[:, :, None], order="F"))[0]
            mask_rle["counts"] = mask_rle["counts"].decode("utf-8")
            json_list.append(
                {"file_name": input_file_name, "category_id": dataset_id, "segmentation": mask_rle}
            )
        return json_list

    def _mask_to_boundary(self, mask: np.ndarray, dilation_ratio=0.02):
        """What erosion by `dilation_ratio` of the image diagonal removes; uint8 [H, W]."""
        assert mask.ndim == 2, "mask_to_boundary expects a 2-dimensional image"
        h, w = mask.shape
        dilation = max(1, int(round(dilation_ratio * np.sqrt(h**2 + w**2))))

        padded_mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        eroded = cv2.erode(padded_mask, np.ones((3, 3), dtype=np.uint8), iterations=dilation)
        return mask - eroded[1:-1, 1:-1]
