import glob
import logging
import numpy as np
import os
import tempfile
from collections import OrderedDict
import torch
from PIL import Image

from detectron2.data.catalog import MetadataCatalog
from detectron2.utils import comm
from detectron2.utils.file_io import PathManager

from .evaluator import DatasetEvaluator


class CityscapesEvaluator(DatasetEvaluator):
    """
    Base of the evaluators that run the cityscapes API on files written to a temporary
    directory. They work on one machine only, evaluate() synchronizes and has to be called
    on all ranks, and only the main process evaluates.
    """

    def __init__(self, dataset_name):
        self._metadata = MetadataCatalog.get(dataset_name)
        self._cpu_device = torch.device("cpu")
        self._logger = logging.getLogger(__name__)

    def reset(self):
        self._working_dir = tempfile.TemporaryDirectory(prefix="cityscapes_eval_")
        self._temp_dir = self._working_dir.name
        # All ranks write into the directory of the first one.
        assert (
            comm.get_local_size() == comm.get_world_size()
        ), "CityscapesEvaluator currently do not work with multiple machines."
        self._temp_dir = comm.all_gather(self._temp_dir)[0]
        if self._temp_dir != self._working_dir.name:
            self._working_dir.cleanup()
        self._logger.info(
            "Writing cityscapes results to temporary directory {} ...".format(self._temp_dir)
        )

    def _pred_path(self, input, suffix):
        basename = os.path.splitext(os.path.basename(input["file_name"]))[0]
        return os.path.join(self._temp_dir, basename + suffix)

    def _evaluate_img_lists(self, cityscapes_eval, gt_suffix, get_prediction):
        """`get_prediction`: (args, ground truth file) -> prediction file."""
        self._logger.info("Evaluating results under {} ...".format(self._temp_dir))

        args = cityscapes_eval.args
        args.predictionPath = os.path.abspath(self._temp_dir)
        args.predictionWalk = None
        args.JSONOutput = False
        args.colorized = False

        gt_dir = PathManager.get_local_path(self._metadata.gt_dir)
        gt_files = glob.glob(os.path.join(gt_dir, "*", "*_gtFine_" + gt_suffix))
        assert len(
            gt_files
        ), "Cannot find any ground truth images to use for evaluation. Searched for: {}".format(
            args.groundTruthSearch
        )
        predictions = [get_prediction(args, gt) for gt in gt_files]
        results = cityscapes_eval.evaluateImgLists(predictions, gt_files, args)
        self._working_dir.cleanup()
        return results


class CityscapesInstanceEvaluator(CityscapesEvaluator):

    def process(self, inputs, outputs):
        from deeplearning.projects.cityscapesApi.cityscapesscripts.helpers.labels import name2label

        for input, output in zip(inputs, outputs):
            # The API wants a prediction file for every image, even an empty one.
            with open(self._pred_path(input, "_pred.txt"), "w") as fout:
                if "instances" not in output:
                    continue
                output = output["instances"].to(self._cpu_device)
                for i in range(len(output)):
                    classes = self._metadata.thing_classes[output.pred_classes[i]]
                    png_filename = self._pred_path(input, "_{}_{}.png".format(i, classes))
                    mask = output.pred_masks[i].numpy().astype("uint8")
                    Image.fromarray(mask * 255).save(png_filename)
                    fout.write(
                        "{} {} {}\n".format(
                            os.path.basename(png_filename), name2label[classes].id, output.scores[i]
                        )
                    )

    def evaluate(self):
        comm.synchronize()
        if comm.get_rank() > 0:
            return
        import deeplearning.projects.cityscapesApi.cityscapesscripts.evaluation.evalInstanceLevelSemanticLabeling as cityscapes_eval  # noqa: E501

        cityscapes_eval.args.gtInstancesFile = os.path.join(self._temp_dir, "gtInstances.json")
        results = self._evaluate_img_lists(
            cityscapes_eval,
            "instanceIds.png",
            lambda args, gt: cityscapes_eval.getPrediction(gt, args),
        )["averages"]
        return OrderedDict(segm={"AP": results["allAp"] * 100, "AP50": results["allAp50%"] * 100})


class CityscapesSemSegEvaluator(CityscapesEvaluator):

    def process(self, inputs, outputs):
        from deeplearning.projects.cityscapesApi.cityscapesscripts.helpers.labels import (
            trainId2label,
        )

        for input, output in zip(inputs, outputs):
            output = output["sem_seg"].argmax(dim=0).to(self._cpu_device).numpy()
            pred = 255 * np.ones(output.shape, dtype=np.uint8)
            for train_id, label in trainId2label.items():
                if label.ignoreInEval:
                    continue
                pred[output == train_id] = label.id
            Image.fromarray(pred).save(self._pred_path(input, "_pred.png"))

    def evaluate(self):
        comm.synchronize()
        if comm.get_rank() > 0:
            return
        # Imported this late because the module reads CITYSCAPES_DATASET when it loads.
        import deeplearning.projects.cityscapesApi.cityscapesscripts.evaluation.evalPixelLevelSemanticLabeling as cityscapes_eval  # noqa: E501

        results = self._evaluate_img_lists(
            cityscapes_eval, "labelIds.png", cityscapes_eval.getPrediction
        )
        return OrderedDict(
            sem_seg={
                "IoU": 100.0 * results["averageScoreClasses"],
                "iIoU": 100.0 * results["averageScoreInstClasses"],
                "IoU_sup": 100.0 * results["averageScoreCategories"],
                "iIoU_sup": 100.0 * results["averageScoreInstCategories"],
            }
        )
