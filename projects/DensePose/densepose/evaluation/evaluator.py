# Copyright (c) Facebook, Inc. and its affiliates.
import contextlib
import copy
import io
import itertools
import logging
import numpy as np
import os
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional
import pycocotools.mask as mask_utils
import torch
from pycocotools.coco import COCO
from tabulate import tabulate

from detectron2.config.config import CfgNode
from detectron2.data.catalog import MetadataCatalog
from detectron2.evaluation.evaluator import DatasetEvaluator
from detectron2.structures.boxes import BoxMode
from detectron2.utils.comm import gather, get_rank, is_main_process, synchronize
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import create_small_table

from densepose.converters.to_chart_result import ToChartResultConverter
from densepose.converters.to_mask import ToMaskConverter
from densepose.data.datasets.coco import maybe_filter_and_map_categories_cocoapi
from densepose.structures.chart import DensePoseChartPredictorOutput
from densepose.structures.chart_result import quantize_densepose_chart_result
from densepose.structures.cse import DensePoseEmbeddingPredictorOutput

from .densepose_coco_evaluation import DensePoseCocoEval, DensePoseEvalMode
from .mesh_alignment_evaluator import MeshAlignmentEvaluator
from .tensor_storage import (
    SingleProcessFileTensorStorage,
    SingleProcessRamTensorStorage,
    SingleProcessTensorStorage,
    SizeData,
    storage_gather,
)


class DensePoseCOCOEvaluator(DatasetEvaluator):
    def __init__(
        self,
        dataset_name,
        distributed,
        output_dir=None,
        evaluator_type: str = "iuv",
        min_iou_threshold: float = 0.5,
        storage: Optional[SingleProcessTensorStorage] = None,
        embedder=None,
        should_evaluate_mesh_alignment: bool = False,
        mesh_alignment_mesh_names: Optional[List[str]] = None,
    ):
        """With a storage, predictions refer to the raw outputs kept there."""
        self._embedder = embedder
        self._distributed = distributed
        self._output_dir = output_dir
        self._evaluator_type = evaluator_type
        self._storage = storage
        self._should_evaluate_mesh_alignment = should_evaluate_mesh_alignment

        assert not (
            should_evaluate_mesh_alignment and embedder is None
        ), "Mesh alignment evaluation is activated, but no vertex embedder provided!"
        if should_evaluate_mesh_alignment:
            self._mesh_alignment_evaluator = MeshAlignmentEvaluator(
                embedder, mesh_alignment_mesh_names
            )

        self._cpu_device = torch.device("cpu")
        self._logger = logging.getLogger(__name__)

        self._metadata = MetadataCatalog.get(dataset_name)
        self._min_threshold = min_iou_threshold
        json_file = PathManager.get_local_path(self._metadata.json_file)
        with contextlib.redirect_stdout(io.StringIO()):
            self._coco_api = COCO(json_file)
        maybe_filter_and_map_categories_cocoapi(dataset_name, self._coco_api)

    def reset(self):
        self._predictions = []

    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            instances = output["instances"].to(self._cpu_device)
            if not instances.has("pred_densepose"):
                continue
            predictions = prediction_to_dict(
                instances,
                input["image_id"],
                self._embedder,
                self._metadata.class_to_mesh_name,
                self._storage is not None,
            )
            if self._storage is not None:
                for prediction in predictions:
                    fields = {name: prediction.pop(name) for name in self._storage.data_schema}
                    prediction["record_id"] = self._storage.put(fields)
                    prediction["rank"] = get_rank()
            self._predictions.extend(predictions)

    def evaluate(self, img_ids=None):
        if self._distributed:
            synchronize()
            predictions = list(itertools.chain(*gather(self._predictions)))
        else:
            predictions = self._predictions

        multi_storage = storage_gather(self._storage) if self._storage is not None else None

        if not is_main_process():
            return
        return copy.deepcopy(self._eval_predictions(predictions, multi_storage, img_ids))

    def _eval_predictions(self, predictions, multi_storage=None, img_ids=None):
        self._logger.info("Preparing results for COCO format ...")

        if self._output_dir:
            PathManager.mkdirs(self._output_dir)
            file_path = os.path.join(self._output_dir, "coco_densepose_predictions.pth")
            with PathManager.open(file_path, "wb") as f:
                torch.save(predictions, f)

        self._logger.info("Evaluating predictions ...")
        res = OrderedDict()
        res["densepose_gps"], res["densepose_gpsm"], res["densepose_segm"] = (
            _evaluate_predictions_on_coco(
                self._coco_api,
                predictions,
                multi_storage,
                self._embedder,
                class_names=self._metadata.get("thing_classes"),
                min_threshold=self._min_threshold,
                img_ids=img_ids,
            )
        )
        if self._should_evaluate_mesh_alignment:
            res["densepose_mesh_alignment"] = self._evaluate_mesh_alignment()
        return res

    def _evaluate_mesh_alignment(self):
        self._logger.info("Mesh alignment evaluation ...")
        mean_ge, mean_gps, per_mesh_metrics = self._mesh_alignment_evaluator.evaluate()
        results = {"GE": mean_ge * 100, "GPS": mean_gps * 100}
        mesh_names = set()
        for metric_name, per_mesh in per_mesh_metrics.items():
            for mesh_name, value in per_mesh.items():
                results[f"{metric_name}-{mesh_name}"] = value * 100
                mesh_names.add(mesh_name)
        self._print_mesh_alignment_results(results, mesh_names)
        return results

    def _print_mesh_alignment_results(self, results: Dict[str, float], mesh_names: Iterable[str]):
        def log_row(title, key_suffix=""):
            ge, gps = (
                f"{results[key]:.4f}" if key in results else " "
                for key in ("GE" + key_suffix, "GPS" + key_suffix)
            )
            self._logger.info(f"| {title:13s} | {ge:7s} | {gps:7s} |")

        self._logger.info("Evaluation results for densepose, mesh alignment:")
        self._logger.info(f'| {"Mesh":13s} | {"GErr":7s} | {"GPS":7s} |')
        self._logger.info("| :-----------: | :-----: | :-----: |")
        for mesh_name in mesh_names:
            log_row(mesh_name, f"-{mesh_name}")
        self._logger.info("| :-------------------------------: |")
        log_row("MEAN")


def prediction_to_dict(instances, img_id, embedder, class_to_mesh_name, use_storage):
    scores = instances.scores.tolist()
    classes = instances.pred_classes.tolist()
    boxes_xywh = BoxMode.convert(
        instances.pred_boxes.tensor.clone(), BoxMode.XYXY_ABS, BoxMode.XYWH_ABS
    )

    if isinstance(instances.pred_densepose, DensePoseEmbeddingPredictorOutput):
        results_densepose = densepose_cse_predictions_to_dict(
            instances, embedder, class_to_mesh_name, use_storage
        )
    elif isinstance(instances.pred_densepose, DensePoseChartPredictorOutput):
        if use_storage:
            results_densepose = densepose_chart_predictions_to_storage_dict(instances)
        else:
            results_densepose = densepose_chart_predictions_to_dict(instances)

    return [
        {
            "image_id": img_id,
            "category_id": classes[k],
            "bbox": boxes_xywh[k].tolist(),
            "score": scores[k],
            **results_densepose[k],
        }
        for k in range(len(instances))
    ]


def densepose_chart_predictions_to_dict(instances):
    segmentations = ToMaskConverter.convert(
        instances.pred_densepose, instances.pred_boxes, instances.image_size
    )
    results = []
    for k in range(len(instances)):
        quantized = quantize_densepose_chart_result(
            ToChartResultConverter.convert(instances.pred_densepose[k], instances.pred_boxes[k])
        )
        quantized.labels_uv_uint8 = quantized.labels_uv_uint8.cpu()
        segmentation = mask_utils.encode(
            np.require(segmentations.tensor[k].numpy(), dtype=np.uint8, requirements=["F"])
        )
        segmentation["counts"] = segmentation["counts"].decode("utf-8")
        results.append({"densepose": quantized, "segmentation": segmentation})
    return results


def _raw_outputs_to_dicts(instances, names):
    return [
        {name: getattr(instances.pred_densepose[k], name)[0].cpu() for name in names}
        for k in range(len(instances))
    ]


def densepose_chart_predictions_to_storage_dict(instances):
    return _raw_outputs_to_dicts(instances, ("coarse_segm", "fine_segm", "u", "v"))


def densepose_cse_predictions_to_dict(instances, embedder, class_to_mesh_name, use_storage):
    return _raw_outputs_to_dicts(instances, ("coarse_segm", "embedding"))


def _evaluate_predictions_on_coco(
    coco_gt,
    coco_results,
    multi_storage=None,
    embedder=None,
    class_names=None,
    min_threshold: float = 0.5,
    img_ids=None,
):
    """Returns the metrics of the modes GPS, GPSm and IoU, in this order."""
    logger = logging.getLogger(__name__)

    densepose_metrics = _get_densepose_metrics(min_threshold)
    if len(coco_results) == 0:  # cocoapi does not handle empty results very well
        logger.warn("No predictions from the model! Set scores to -1")
        return tuple({metric: -1 for metric in densepose_metrics} for _ in range(3))

    coco_dt = coco_gt.loadRes(coco_results)
    return [
        _derive_results_from_coco_eval(
            DensePoseCocoEval(
                coco_gt,
                coco_dt,
                "densepose",
                multi_storage,
                embedder,
                dpEvalMode=getattr(DensePoseEvalMode, eval_mode_name),
            ),
            eval_mode_name,
            densepose_metrics,
            class_names,
            min_threshold,
            img_ids,
        )
        for eval_mode_name in ["GPS", "GPSM", "IOU"]
    ]


def _get_densepose_metrics(min_threshold: float = 0.5):
    metrics = ["AP"]
    for name, max_threshold in (("AP20", 0.201), ("AP30", 0.301), ("AP40", 0.401)):
        if min_threshold <= max_threshold:
            metrics.append(name)
    return metrics + ["AP50", "AP75", "APm", "APl", "AR", "AR50", "AR75", "ARm", "ARl"]


def _derive_results_from_coco_eval(
    coco_eval, eval_mode_name, metrics, class_names, min_threshold: float, img_ids
):
    if img_ids is not None:
        coco_eval.params.imgIds = img_ids
    coco_eval.params.iouThrs = np.linspace(
        min_threshold, 0.95, int(np.round((0.95 - min_threshold) / 0.05)) + 1, endpoint=True
    )
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    results = {metric: float(coco_eval.stats[idx] * 100) for idx, metric in enumerate(metrics)}
    logger = logging.getLogger(__name__)
    logger.info(
        f"Evaluation results for densepose, {eval_mode_name} metric: \n"
        + create_small_table(results)
    )
    if class_names is None or len(class_names) <= 1:
        return results

    # precision has dims (iou, recall, cls, area range, max dets)
    precisions = coco_eval.eval["precision"]
    assert len(class_names) == precisions.shape[2]

    results_per_category = []
    for idx, name in enumerate(class_names):
        precision = precisions[:, :, idx, 0, -1]
        precision = precision[precision > -1]
        ap = np.mean(precision) if precision.size else float("nan")
        results_per_category.append((f"{name}", float(ap * 100)))

    n_cols = min(6, len(results_per_category) * 2)
    results_flatten = list(itertools.chain(*results_per_category))
    table = tabulate(
        itertools.zip_longest(*[results_flatten[i::n_cols] for i in range(n_cols)]),
        tablefmt="pipe",
        floatfmt=".3f",
        headers=["category", "AP"] * (n_cols // 2),
        numalign="left",
    )
    logger.info(f"Per-category {eval_mode_name} AP: \n" + table)

    results.update({"AP-" + name: ap for name, ap in results_per_category})
    return results


def build_densepose_evaluator_storage(cfg: CfgNode, output_folder: str):
    storage_spec = cfg.DENSEPOSE_EVALUATION.STORAGE
    if storage_spec == "none":
        return None
    evaluator_type = cfg.DENSEPOSE_EVALUATION.TYPE
    head_cfg = cfg.MODEL.ROI_DENSEPOSE_HEAD
    size = (head_cfg.HEATMAP_SIZE, head_cfg.HEATMAP_SIZE)
    channels = {"coarse_segm": head_cfg.NUM_COARSE_SEGM_CHANNELS}
    if evaluator_type == "iuv":
        channels.update(dict.fromkeys(("fine_segm", "u", "v"), head_cfg.NUM_PATCHES + 1))
    elif evaluator_type == "cse":
        channels["embedding"] = head_cfg.CSE.EMBED_SIZE
    else:
        raise ValueError(f"Unknown evaluator type: {evaluator_type}")
    schema = {
        name: SizeData(dtype="float32", shape=(n_channels, *size))
        for name, n_channels in channels.items()
    }
    if storage_spec == "ram":
        return SingleProcessRamTensorStorage(schema, io.BytesIO())
    if storage_spec == "file":
        fpath = os.path.join(output_folder, f"DensePoseEvaluatorStorage.{get_rank()}.bin")
        PathManager.mkdirs(output_folder)
        return SingleProcessFileTensorStorage(schema, fpath, "wb")
    raise ValueError(f"Unknown storage specification: {storage_spec}")
