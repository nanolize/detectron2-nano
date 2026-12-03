import copy
import itertools
import logging
import torch

from detectron2.config.config import CfgNode
from detectron2.data.catalog import MetadataCatalog
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import create_small_table

from .coco_evaluation import (
    _box_proposal_recall,
    _eval_box_proposals,
    _gather_predictions,
    _predictions_of,
    _save_results_json,
    instances_to_coco_json,
)
from .evaluator import DatasetEvaluator


class LVISEvaluator(DatasetEvaluator):
    """LVIS metrics of proposals (AR), boxes and masks (AP), computed with the LVIS API."""

    def __init__(
        self,
        dataset_name,
        tasks=None,
        distributed=True,
        output_dir=None,
        *,
        max_dets_per_image=None,
    ):
        """
        Args:
            tasks: of "bbox", "segm"; by default, what the predictions hold.
            distributed: evaluate the predictions of all ranks, in the main process.
            max_dets_per_image: detections per image for AP, 300 by default.
        """
        from lvis import LVIS

        self._logger = logging.getLogger(__name__)

        if tasks is not None and isinstance(tasks, CfgNode):
            self._logger.warning(
                "COCO Evaluator instantiated using config, this is deprecated behavior."
                " Please pass in explicit arguments instead."
            )
            tasks = None
        self._tasks = tasks

        self._distributed = distributed
        self._output_dir = output_dir
        self._max_dets_per_image = max_dets_per_image

        self._cpu_device = torch.device("cpu")

        self._metadata = MetadataCatalog.get(dataset_name)
        json_file = PathManager.get_local_path(self._metadata.json_file)
        self._lvis_api = LVIS(json_file)
        # Test set files have no annotations.
        self._do_evaluation = len(self._lvis_api.get_ann_ids()) > 0

    def reset(self):
        self._predictions = []

    def process(self, inputs, outputs):
        self._predictions += _predictions_of(
            inputs, outputs, instances_to_coco_json, self._cpu_device
        )

    def evaluate(self):
        predictions = _gather_predictions(self, "LVISEvaluator")
        if predictions is None:
            return
        if len(predictions) == 0:
            return {}
        if "proposals" in predictions[0]:
            self._eval_box_proposals(predictions)
        if "instances" in predictions[0]:
            self._eval_predictions(predictions)
        return copy.deepcopy(self._results)

    def _tasks_from_predictions(self, predictions):
        for pred in predictions:
            if "segmentation" in pred:
                return ("bbox", "segm")
        return ("bbox",)

    def _eval_predictions(self, predictions):
        self._logger.info("Preparing results in the LVIS format ...")
        lvis_results = list(itertools.chain(*[x["instances"] for x in predictions]))
        tasks = self._tasks or self._tasks_from_predictions(lvis_results)

        # Datasets with COCO's categories carry their id mapping; LVIS ids are 1-based.
        if hasattr(self._metadata, "thing_dataset_id_to_contiguous_id"):
            dataset_ids = {
                v: k for k, v in self._metadata.thing_dataset_id_to_contiguous_id.items()
            }
            for result in lvis_results:
                result["category_id"] = dataset_ids[result["category_id"]]
        else:
            for result in lvis_results:
                result["category_id"] += 1

        _save_results_json(self, lvis_results, "lvis_instances_results.json")

        if not self._do_evaluation:
            self._logger.info("Annotations are not available for evaluation.")
            return

        self._logger.info("Evaluating predictions ...")
        for task in sorted(tasks):
            self._results[task] = _evaluate_predictions_on_lvis(
                self._lvis_api,
                lvis_results,
                task,
                max_dets_per_image=self._max_dets_per_image,
                class_names=self._metadata.get("thing_classes"),
            )

    def _eval_box_proposals(self, predictions):
        _eval_box_proposals(self, predictions, self._lvis_api, _evaluate_box_proposals)


def _evaluate_box_proposals(dataset_predictions, lvis_api, thresholds=None, area="all", limit=None):

    def load_gt(image_id):
        return lvis_api.load_anns(lvis_api.get_ann_ids(img_ids=[image_id]))

    return _box_proposal_recall(dataset_predictions, load_gt, thresholds, area, limit)


def _evaluate_predictions_on_lvis(
    lvis_gt, lvis_results, iou_type, max_dets_per_image=None, class_names=None
):
    """`class_names` is not used."""
    metrics = {
        "bbox": ["AP", "AP50", "AP75", "APs", "APm", "APl", "APr", "APc", "APf"],
        "segm": ["AP", "AP50", "AP75", "APs", "APm", "APl", "APr", "APc", "APf"],
    }[iou_type]

    logger = logging.getLogger(__name__)

    if len(lvis_results) == 0:
        logger.warning("No predictions from the model!")
        return {metric: float("nan") for metric in metrics}

    if iou_type == "segm":
        # as in _evaluate_predictions_on_coco
        lvis_results = copy.deepcopy(lvis_results)
        for c in lvis_results:
            c.pop("bbox", None)

    if max_dets_per_image is None:
        max_dets_per_image = 300

    from lvis import LVISEval, LVISResults

    logger.info(f"Evaluating with max detections per image = {max_dets_per_image}")
    lvis_results = LVISResults(lvis_gt, lvis_results, max_dets=max_dets_per_image)
    lvis_eval = LVISEval(lvis_gt, lvis_results, iou_type)
    lvis_eval.run()
    lvis_eval.print_results()

    results = lvis_eval.get_results()
    results = {metric: float(results[metric] * 100) for metric in metrics}
    logger.info("Evaluation results for {}: \n".format(iou_type) + create_small_table(results))
    return results
