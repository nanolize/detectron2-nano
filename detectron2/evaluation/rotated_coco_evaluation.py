import itertools
import numpy as np
import torch
from pycocotools.cocoeval import COCOeval, maskUtils

from detectron2.structures.boxes import BoxMode
from detectron2.structures.rotated_boxes import RotatedBoxes, pairwise_iou

from .coco_evaluation import COCOEvaluator, _predictions_of, _save_results_json


class RotatedCOCOeval(COCOeval):
    @staticmethod
    def is_rotated(box_list):
        if type(box_list) is np.ndarray:
            return box_list.shape[1] == 5
        if type(box_list) is list:
            if box_list == []:
                return False
            return np.all(
                np.array([len(obj) == 5 and type(obj) in (list, np.ndarray) for obj in box_list])
            )
        return False

    @staticmethod
    def boxlist_to_tensor(boxlist, output_box_dim):
        if type(boxlist) is np.ndarray:
            box_tensor = torch.from_numpy(boxlist)
        elif type(boxlist) is list:
            if boxlist == []:
                return torch.zeros((0, output_box_dim), dtype=torch.float32)
            box_tensor = torch.FloatTensor(boxlist)
        else:
            raise Exception("Unrecognized boxlist type")

        input_box_dim = box_tensor.shape[1]
        if input_box_dim != output_box_dim:
            if input_box_dim == 4 and output_box_dim == 5:
                box_tensor = BoxMode.convert(box_tensor, BoxMode.XYWH_ABS, BoxMode.XYWHA_ABS)
            else:
                raise Exception(
                    "Unable to convert from {}-dim box to {}-dim box".format(
                        input_box_dim, output_box_dim
                    )
                )
        return box_tensor

    def compute_iou_dt_gt(self, dt, gt, is_crowd):
        if self.is_rotated(dt) or self.is_rotated(gt):
            assert all(c == 0 for c in is_crowd)
            dt = RotatedBoxes(self.boxlist_to_tensor(dt, output_box_dim=5))
            gt = RotatedBoxes(self.boxlist_to_tensor(gt, output_box_dim=5))
            return pairwise_iou(dt, gt)
        return maskUtils.iou(dt, gt, is_crowd)

    def computeIoU(self, imgId: int, catId: int):
        p = self.params
        catIds = [catId] if p.useCats else p.catIds
        gt = [g for cId in catIds for g in self._gts[imgId, cId]]
        dt = [d for cId in catIds for d in self._dts[imgId, cId]]
        if len(gt) == 0 or len(dt) == 0:
            return []

        inds = np.argsort([-d["score"] for d in dt], kind="mergesort")
        dt = [dt[i] for i in inds[: p.maxDets[-1]]]

        assert p.iouType == "bbox", "unsupported iouType for iou computation"

        return self.compute_iou_dt_gt(
            [d["bbox"] for d in dt], [g["bbox"] for g in gt], [int(g["iscrowd"]) for g in gt]
        )


class RotatedCOCOEvaluator(COCOEvaluator):
    """
    COCOEvaluator for rotated boxes (XYWHA_ABS), bbox task only. Matching goes by IoU alone
    and ignores angle differences.
    """

    def process(self, inputs, outputs):
        self._predictions += _predictions_of(
            inputs, outputs, self.instances_to_json, self._cpu_device
        )

    def instances_to_json(self, instances, img_id):
        num_instance = len(instances)
        if num_instance == 0:
            return []

        boxes = instances.pred_boxes.tensor.numpy()
        if boxes.shape[1] == 4:
            boxes = BoxMode.convert(boxes, BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
        boxes = boxes.tolist()
        scores = instances.scores.tolist()
        classes = instances.pred_classes.tolist()
        return [
            {"image_id": img_id, "category_id": classes[k], "bbox": boxes[k], "score": scores[k]}
            for k in range(num_instance)
        ]

    def _eval_predictions(self, predictions, img_ids=None):
        """`img_ids` is not used."""
        self._logger.info("Preparing results for COCO format ...")
        coco_results = list(itertools.chain(*[x["instances"] for x in predictions]))

        if hasattr(self._metadata, "thing_dataset_id_to_contiguous_id"):
            dataset_ids = {
                v: k for k, v in self._metadata.thing_dataset_id_to_contiguous_id.items()
            }
            for result in coco_results:
                result["category_id"] = dataset_ids[result["category_id"]]

        _save_results_json(self, coco_results, "coco_instances_results.json")

        if not self._do_evaluation:
            self._logger.info("Annotations are not available for evaluation.")
            return

        self._logger.info("Evaluating predictions ...")

        assert self._tasks is None or set(self._tasks) == {
            "bbox"
        }, "[RotatedCOCOEvaluator] Only bbox evaluation is supported"
        # pycocotools cannot evaluate an empty list of results
        coco_eval = (
            self._evaluate_predictions_on_coco(self._coco_api, coco_results)
            if len(coco_results) > 0
            else None
        )
        self._results["bbox"] = self._derive_coco_results(
            coco_eval, "bbox", class_names=self._metadata.get("thing_classes")
        )

    def _evaluate_predictions_on_coco(self, coco_gt, coco_results):
        assert len(coco_results) > 0

        coco_eval = RotatedCOCOeval(coco_gt, coco_gt.loadRes(coco_results), iouType="bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        return coco_eval
