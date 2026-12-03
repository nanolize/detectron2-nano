import contextlib
import copy
import io
import itertools
import json
import logging
import numpy as np
import os
import pickle
from collections import OrderedDict
import pycocotools.mask as mask_util
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tabulate import tabulate

import detectron2.utils.comm as comm
from detectron2.config.config import CfgNode
from detectron2.data.catalog import MetadataCatalog
from detectron2.data.datasets.coco import convert_to_coco_json
from detectron2.structures.boxes import Boxes, BoxMode, pairwise_iou
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import create_small_table

from .evaluator import DatasetEvaluator

try:
    from detectron2.evaluation.fast_eval_api import COCOeval_opt
except ImportError:
    COCOeval_opt = COCOeval


def _predictions_of(inputs, outputs, to_json, device):
    for input, output in zip(inputs, outputs):
        prediction = {"image_id": input["image_id"]}
        if "instances" in output:
            prediction["instances"] = to_json(output["instances"].to(device), input["image_id"])
        if "proposals" in output:
            prediction["proposals"] = output["proposals"].to(device)
        yield prediction


def _gather_predictions(evaluator, name):
    """
    Predictions of all ranks, saved to the output directory when there are any; None on the
    ranks that do not evaluate. Starts `evaluator._results`.
    """
    if evaluator._distributed:
        comm.synchronize()
        predictions = list(itertools.chain(*comm.gather(evaluator._predictions, dst=0)))
        if not comm.is_main_process():
            return None
    else:
        predictions = evaluator._predictions

    if len(predictions) == 0:
        evaluator._logger.warning(f"[{name}] Did not receive valid predictions.")
    elif evaluator._output_dir:
        PathManager.mkdirs(evaluator._output_dir)
        file_path = os.path.join(evaluator._output_dir, "instances_predictions.pth")
        with PathManager.open(file_path, "wb") as f:
            torch.save(predictions, f)
    evaluator._results = OrderedDict()
    return predictions


def _save_results_json(evaluator, results, file_name):
    if evaluator._output_dir:
        file_path = os.path.join(evaluator._output_dir, file_name)
        evaluator._logger.info("Saving results to {}".format(file_path))
        with PathManager.open(file_path, "w") as f:
            f.write(json.dumps(results))
            f.flush()


def _eval_box_proposals(evaluator, predictions, api, evaluate_fn):
    if evaluator._output_dir:
        proposal_data = {
            "boxes": [p["proposals"].proposal_boxes.tensor.numpy() for p in predictions],
            "objectness_logits": [p["proposals"].objectness_logits.numpy() for p in predictions],
            "ids": [p["image_id"] for p in predictions],
            "bbox_mode": BoxMode.XYXY_ABS.value,
        }
        with PathManager.open(os.path.join(evaluator._output_dir, "box_proposals.pkl"), "wb") as f:
            pickle.dump(proposal_data, f)

    if not evaluator._do_evaluation:
        evaluator._logger.info("Annotations are not available for evaluation.")
        return

    evaluator._logger.info("Evaluating bbox proposals ...")
    res = {}
    for limit in [100, 1000]:
        for area, suffix in {"all": "", "small": "s", "medium": "m", "large": "l"}.items():
            stats = evaluate_fn(predictions, api, area=area, limit=limit)
            res["AR{}@{:d}".format(suffix, limit)] = float(stats["ar"].item() * 100)
    evaluator._logger.info("Proposal metrics: \n" + create_small_table(res))
    evaluator._results["box_proposals"] = res


class COCOEvaluator(DatasetEvaluator):
    """
    COCO metrics of proposals (AR), boxes, masks and keypoints (AP), for any dataset in COCO
    format or in the standard format. Metrics are in [0, 100]; -1 or NaN means the metric
    could not be computed.
    """

    def __init__(
        self,
        dataset_name,
        tasks=None,
        distributed=True,
        output_dir=None,
        *,
        max_dets_per_image=None,
        use_fast_impl=True,
        kpt_oks_sigmas=(),
        allow_cached_coco=True,
    ):
        """
        Args:
            dataset_name: without "json_file" in its metadata, the dataset is converted to a
                COCO json in `output_dir`, reused on later runs if `allow_cached_coco`.
            tasks: of "bbox", "segm", "keypoints"; by default, what the predictions hold.
            distributed: evaluate the predictions of all ranks, in the main process.
            max_dets_per_image: detections per image for AP, 100 by default. Keypoints keep 20.
            use_fast_impl: use COCOeval_opt, which is not the official implementation.
            kpt_oks_sigmas: one per keypoint; COCO's own when empty.
        """
        self._logger = logging.getLogger(__name__)
        self._distributed = distributed
        self._output_dir = output_dir

        if use_fast_impl and (COCOeval_opt is COCOeval):
            self._logger.info("Fast COCO eval is not built. Falling back to official COCO eval.")
            use_fast_impl = False
        self._use_fast_impl = use_fast_impl

        # COCOeval wants three limits and reports AP at the third.
        self._max_dets_per_image = [1, 10, 100 if max_dets_per_image is None else max_dets_per_image]

        if tasks is not None and isinstance(tasks, CfgNode):
            kpt_oks_sigmas = kpt_oks_sigmas or tasks.TEST.KEYPOINT_OKS_SIGMAS
            self._logger.warning(
                "COCO Evaluator instantiated using config, this is deprecated behavior."
                " Please pass in explicit arguments instead."
            )
            tasks = None
        self._tasks = tasks

        self._cpu_device = torch.device("cpu")

        self._metadata = MetadataCatalog.get(dataset_name)
        if not hasattr(self._metadata, "json_file"):
            if output_dir is None:
                raise ValueError(
                    "output_dir must be provided to COCOEvaluator "
                    "for datasets not in COCO format."
                )
            self._logger.info(f"Trying to convert '{dataset_name}' to COCO format ...")

            cache_path = os.path.join(output_dir, f"{dataset_name}_coco_format.json")
            self._metadata.json_file = cache_path
            convert_to_coco_json(dataset_name, cache_path, allow_cached=allow_cached_coco)

        json_file = PathManager.get_local_path(self._metadata.json_file)
        with contextlib.redirect_stdout(io.StringIO()):
            self._coco_api = COCO(json_file)

        # Test set files have no annotations.
        self._do_evaluation = "annotations" in self._coco_api.dataset
        if self._do_evaluation:
            self._kpt_oks_sigmas = kpt_oks_sigmas

    def reset(self):
        self._predictions = []

    def process(self, inputs, outputs):
        self._predictions += [
            p
            for p in _predictions_of(inputs, outputs, instances_to_coco_json, self._cpu_device)
            if len(p) > 1
        ]

    def evaluate(self, img_ids=None):
        predictions = _gather_predictions(self, "COCOEvaluator")
        if not predictions:
            return {}
        if "proposals" in predictions[0]:
            self._eval_box_proposals(predictions)
        if "instances" in predictions[0]:
            self._eval_predictions(predictions, img_ids=img_ids)
        return copy.deepcopy(self._results)

    def _tasks_from_predictions(self, predictions):
        tasks = {"bbox"}
        for pred in predictions:
            if "segmentation" in pred:
                tasks.add("segm")
            if "keypoints" in pred:
                tasks.add("keypoints")
        return sorted(tasks)

    def _eval_predictions(self, predictions, img_ids=None):
        self._logger.info("Preparing results for COCO format ...")
        coco_results = list(itertools.chain(*[x["instances"] for x in predictions]))
        tasks = self._tasks or self._tasks_from_predictions(coco_results)

        if hasattr(self._metadata, "thing_dataset_id_to_contiguous_id"):
            dataset_ids = {
                v: k for k, v in self._metadata.thing_dataset_id_to_contiguous_id.items()
            }
            num_classes = len(self._metadata.thing_dataset_id_to_contiguous_id)
            assert min(dataset_ids) == 0 and max(dataset_ids) == num_classes - 1
            for result in coco_results:
                category_id = result["category_id"]
                assert category_id < num_classes, (
                    f"A prediction has class={category_id}, "
                    f"but the dataset only has {num_classes} classes and "
                    f"predicted class id should be in [0, {num_classes - 1}]."
                )
                result["category_id"] = dataset_ids[category_id]

        _save_results_json(self, coco_results, "coco_instances_results.json")

        if not self._do_evaluation:
            self._logger.info("Annotations are not available for evaluation.")
            return

        self._logger.info(
            "Evaluating predictions with {} COCO API...".format(
                "unofficial" if self._use_fast_impl else "official"
            )
        )
        for task in sorted(tasks):
            assert task in {"bbox", "segm", "keypoints"}, f"Got unknown task: {task}!"
            # pycocotools cannot evaluate an empty list of results
            coco_eval = (
                _evaluate_predictions_on_coco(
                    self._coco_api,
                    coco_results,
                    task,
                    kpt_oks_sigmas=self._kpt_oks_sigmas,
                    cocoeval_fn=COCOeval_opt if self._use_fast_impl else COCOeval,
                    img_ids=img_ids,
                    max_dets_per_image=self._max_dets_per_image,
                )
                if len(coco_results) > 0
                else None
            )
            self._results[task] = self._derive_coco_results(
                coco_eval, task, class_names=self._metadata.get("thing_classes")
            )

    def _eval_box_proposals(self, predictions):
        _eval_box_proposals(self, predictions, self._coco_api, _evaluate_box_proposals)

    def _derive_coco_results(self, coco_eval, iou_type, class_names=None):
        """
        {metric: score} of a summarized COCOeval (None: the model predicted nothing), with
        "AP-<class>" entries when there is more than one name in `class_names`.
        """
        metrics = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
        if iou_type == "keypoints":
            metrics.remove("APs")

        if coco_eval is None:
            self._logger.warning("No predictions from the model!")
            return {metric: float("nan") for metric in metrics}

        results = {
            metric: float(coco_eval.stats[idx] * 100 if coco_eval.stats[idx] >= 0 else "nan")
            for idx, metric in enumerate(metrics)
        }
        self._logger.info(
            "Evaluation results for {}: \n".format(iou_type) + create_small_table(results)
        )
        if not np.isfinite(sum(results.values())):
            self._logger.info("Some metrics cannot be computed and is shown as NaN.")

        if class_names is None or len(class_names) <= 1:
            return results

        # precision: (iou, recall, class, area range, max dets)
        precisions = coco_eval.eval["precision"]
        assert len(class_names) == precisions.shape[2]

        results_per_category = []
        for idx, name in enumerate(class_names):
            # all areas, the largest number of detections
            precision = precisions[:, :, idx, 0, -1]
            precision = precision[precision > -1]
            ap = np.mean(precision) if precision.size else float("nan")
            results_per_category.append(("{}".format(name), float(ap * 100)))

        n_cols = min(6, len(results_per_category) * 2)
        flat = list(itertools.chain(*results_per_category))
        table = tabulate(
            itertools.zip_longest(*[flat[i::n_cols] for i in range(n_cols)]),
            tablefmt="pipe",
            floatfmt=".3f",
            headers=["category", "AP"] * (n_cols // 2),
            numalign="left",
        )
        self._logger.info("Per-category {} AP: \n".format(iou_type) + table)

        results.update({"AP-" + name: ap for name, ap in results_per_category})
        return results


def instances_to_coco_json(instances, img_id):
    """
    COCO-format results of the predictions in `instances`, on CPU. Shifts the x, y of its
    pred_keypoints by -0.5 in place.
    """
    num_instance = len(instances)
    if num_instance == 0:
        return []

    boxes = BoxMode.convert(
        instances.pred_boxes.tensor.numpy(), BoxMode.XYXY_ABS, BoxMode.XYWH_ABS
    ).tolist()
    scores = instances.scores.tolist()
    classes = instances.pred_classes.tolist()
    results = [
        {"image_id": img_id, "category_id": classes[k], "bbox": boxes[k], "score": scores[k]}
        for k in range(num_instance)
    ]

    if instances.has("pred_masks"):
        # RLE, since the evaluator keeps the masks of the whole dataset in memory
        for result, mask in zip(results, instances.pred_masks):
            rle = mask_util.encode(np.array(mask[:, :, None], order="F", dtype="uint8"))[0]
            rle["counts"] = rle["counts"].decode("utf-8")
            result["segmentation"] = rle

    if instances.has("pred_keypoints"):
        # COCO keypoints are pixel indices, see load_coco_json.
        keypoints = instances.pred_keypoints
        for result, kpts in zip(results, keypoints):
            kpts[:, :2] -= 0.5
            result["keypoints"] = kpts.flatten().tolist()
    return results


_AREA_RANGES = {
    "all": [0**2, 1e5**2],
    "small": [0**2, 32**2],
    "medium": [32**2, 96**2],
    "large": [96**2, 1e5**2],
    "96-128": [96**2, 128**2],
    "128-256": [128**2, 256**2],
    "256-512": [256**2, 512**2],
    "512-inf": [512**2, 1e5**2],
}


def _box_proposal_recall(dataset_predictions, load_gt, thresholds, area, limit):
    """
    Recall of the ground truth boxes with an area in the range `area`, by the `limit` best
    proposals per image. `load_gt` gives the ground truth annotations of an image id.
    """
    assert area in _AREA_RANGES, "Unknown area range: {}".format(area)
    min_area, max_area = _AREA_RANGES[area]
    gt_overlaps = []
    num_pos = 0

    for prediction_dict in dataset_predictions:
        predictions = prediction_dict["proposals"]
        predictions = predictions[predictions.objectness_logits.sort(descending=True)[1]]

        anno = load_gt(prediction_dict["image_id"])
        gt_boxes = [BoxMode.convert(o["bbox"], BoxMode.XYWH_ABS, BoxMode.XYXY_ABS) for o in anno]
        gt_boxes = Boxes(torch.as_tensor(gt_boxes).reshape(-1, 4))
        gt_areas = torch.as_tensor([o["area"] for o in anno])

        if len(gt_boxes) == 0 or len(predictions) == 0:
            continue

        gt_boxes = gt_boxes[(gt_areas >= min_area) & (gt_areas <= max_area)]
        num_pos += len(gt_boxes)
        if len(gt_boxes) == 0:
            continue

        if limit is not None and len(predictions) > limit:
            predictions = predictions[:limit]

        overlaps = pairwise_iou(predictions.proposal_boxes, gt_boxes)

        # Greedy one-to-one matching: take the best covered ground truth box with the
        # proposal that covers it best, and set both aside.
        _gt_overlaps = torch.zeros(len(gt_boxes))
        for j in range(min(len(predictions), len(gt_boxes))):
            max_overlaps, argmax_overlaps = overlaps.max(dim=0)
            gt_ovr, gt_ind = max_overlaps.max(dim=0)
            assert gt_ovr >= 0
            box_ind = argmax_overlaps[gt_ind]
            _gt_overlaps[j] = overlaps[box_ind, gt_ind]
            assert _gt_overlaps[j] == gt_ovr
            overlaps[box_ind, :] = -1
            overlaps[:, gt_ind] = -1
        gt_overlaps.append(_gt_overlaps)

    gt_overlaps = (
        torch.cat(gt_overlaps, dim=0) if len(gt_overlaps) else torch.zeros(0, dtype=torch.float32)
    )
    gt_overlaps, _ = torch.sort(gt_overlaps)

    if thresholds is None:
        thresholds = torch.arange(0.5, 0.95 + 1e-5, 0.05, dtype=torch.float32)
    recalls = torch.zeros_like(thresholds)
    for i, t in enumerate(thresholds):
        recalls[i] = (gt_overlaps >= t).float().sum() / float(num_pos)
    return {
        "ar": recalls.mean(),
        "recalls": recalls,
        "thresholds": thresholds,
        "gt_overlaps": gt_overlaps,
        "num_pos": num_pos,
    }


def _evaluate_box_proposals(dataset_predictions, coco_api, thresholds=None, area="all", limit=None):

    def load_gt(image_id):
        anno = coco_api.loadAnns(coco_api.getAnnIds(imgIds=image_id))
        return [obj for obj in anno if obj["iscrowd"] == 0]

    return _box_proposal_recall(dataset_predictions, load_gt, thresholds, area, limit)


def _evaluate_predictions_on_coco(
    coco_gt,
    coco_results,
    iou_type,
    kpt_oks_sigmas=None,
    cocoeval_fn=COCOeval_opt,
    img_ids=None,
    max_dets_per_image=None,
):
    assert len(coco_results) > 0

    if iou_type == "segm":
        # With a bbox the COCO API takes the box area as the instance area, which changes
        # what is small, medium and large: drop the boxes so that it takes the mask area.
        coco_results = copy.deepcopy(coco_results)
        for c in coco_results:
            c.pop("bbox", None)

    coco_dt = coco_gt.loadRes(coco_results)
    coco_eval = cocoeval_fn(coco_gt, coco_dt, iou_type)
    if max_dets_per_image is None:
        max_dets_per_image = [1, 10, 100]
    else:
        assert (
            len(max_dets_per_image) >= 3
        ), "COCOeval requires maxDets (and max_dets_per_image) to have length at least 3"
        if max_dets_per_image[2] != 100:
            coco_eval = COCOevalMaxDets(coco_gt, coco_dt, iou_type)
    if iou_type != "keypoints":
        coco_eval.params.maxDets = max_dets_per_image

    if img_ids is not None:
        coco_eval.params.imgIds = img_ids

    if iou_type == "keypoints":
        if kpt_oks_sigmas:
            assert hasattr(coco_eval.params, "kpt_oks_sigmas"), "pycocotools is too old!"
            coco_eval.params.kpt_oks_sigmas = np.array(kpt_oks_sigmas)
        # The COCO API needs keypoints on every detection and ground truth: look at the first.
        num_keypoints_dt = len(coco_results[0]["keypoints"]) // 3
        num_keypoints_gt = len(next(iter(coco_gt.anns.values()))["keypoints"]) // 3
        num_keypoints_oks = len(coco_eval.params.kpt_oks_sigmas)
        assert num_keypoints_oks == num_keypoints_dt == num_keypoints_gt, (
            f"[COCOEvaluator] Prediction contain {num_keypoints_dt} keypoints. "
            f"Ground truth contains {num_keypoints_gt} keypoints. "
            f"The length of cfg.TEST.KEYPOINT_OKS_SIGMAS is {num_keypoints_oks}. "
            "They have to agree with each other. For meaning of OKS, please refer to "
            "http://cocodataset.org/#keypoints-eval."
        )

    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    return coco_eval


class COCOevalMaxDets(COCOeval):
    """COCOeval whose summary takes AP and AR at params.maxDets instead of at 1, 10 and 100."""

    def summarize(self):
        if not self.eval:
            raise Exception("Please run accumulate() first")
        p = self.params

        def stat(ap, iouThr=None, areaRng="all", maxDets=100):
            # precision: [T, R, K, A, M], recall: [T, K, A, M]
            s = self.eval["precision" if ap else "recall"]
            if iouThr is not None:
                s = s[np.where(iouThr == p.iouThrs)[0]]
            aind = [i for i, label in enumerate(p.areaRngLbl) if label == areaRng]
            mind = [i for i, dets in enumerate(p.maxDets) if dets == maxDets]
            s = s[..., aind, mind]
            s = s[s > -1]
            mean_s = np.mean(s) if len(s) else -1
            print(
                " {:<18} {} @[ IoU={:<9} | area={:>6s} | maxDets={:>3d} ] = {:0.3f}".format(
                    "Average Precision" if ap else "Average Recall",
                    "(AP)" if ap else "(AR)",
                    "{:0.2f}:{:0.2f}".format(p.iouThrs[0], p.iouThrs[-1])
                    if iouThr is None
                    else "{:0.2f}".format(iouThr),
                    areaRng,
                    maxDets,
                    mean_s,
                )
            )
            return mean_s

        if p.iouType in ("segm", "bbox"):
            m = p.maxDets
            stats = [stat(1, iou, maxDets=m[2]) for iou in (None, 0.5, 0.75)]
            stats += [stat(1, areaRng=a, maxDets=m[2]) for a in ("small", "medium", "large")]
            stats += [stat(0, maxDets=dets) for dets in m[:3]]
            stats += [stat(0, areaRng=a, maxDets=m[2]) for a in ("small", "medium", "large")]
        elif p.iouType == "keypoints":
            stats = []
            for ap in (1, 0):
                stats += [stat(ap, iou, maxDets=20) for iou in (None, 0.5, 0.75)]
                stats += [stat(ap, areaRng=a, maxDets=20) for a in ("medium", "large")]
        self.stats = np.array(stats, dtype=float)

    def __str__(self):
        self.summarize()
