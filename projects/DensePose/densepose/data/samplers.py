# Copyright (c) Facebook, Inc. and its affiliates.
import random
from typing import Any, Callable, Dict, List, Optional, Tuple
import torch
from torch.nn import functional as F

from detectron2.config.config import CfgNode
from detectron2.structures.boxes import BoxMode
from detectron2.structures.instances import Instances
from detectron2.structures.masks import BitMasks

from densepose.converters.base import IntTupleBox, make_int_box
from densepose.converters.to_chart_result import (
    ToChartResultConverter,
    ToChartResultConverterWithConfidences,
)
from densepose.converters.to_mask import ToMaskConverter
from densepose.modeling.cse.utils import squared_euclidean_distance_matrix
from densepose.structures.data_relative import DensePoseDataRelative
from densepose.structures.list import DensePoseList

from .utils import get_class_to_mesh_name_mapping

ModelOutput = Dict[str, Any]
SampledData = Dict[str, Any]

# coarse segmentation label (1..14) of each fine segmentation label (index 0 is background)
_FINE_TO_COARSE_SEGMENTATION = torch.tensor(
    [0, 1, 1, 2, 3, 4, 5, 6, 7, 6, 7, 8, 9, 8, 9, 10, 11, 10, 11, 12, 13, 12, 13, 14, 14]
)


def _resize_scores(scores: torch.Tensor) -> torch.Tensor:
    sz = DensePoseDataRelative.MASK_SIZE
    return F.interpolate(scores, (sz, sz), mode="bilinear", align_corners=False)


class DensePoseBaseSampler:
    """
    Turns the chart predictions of `Instances` into a `DensePoseList` of annotations with at
    most `count_per_class` points per body part; subclasses choose the points.
    """

    def __init__(self, count_per_class: int = 8):
        self.count_per_class = count_per_class

    def __call__(self, instances: Instances) -> DensePoseList:
        boxes_xyxy_abs = instances.pred_boxes.tensor.clone().cpu()
        boxes_xywh_abs = BoxMode.convert(boxes_xyxy_abs, BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
        dp_datas = []
        for i in range(len(boxes_xywh_abs)):
            annotation = self._sample(instances[i], make_int_box(boxes_xywh_abs[i]))
            annotation[DensePoseDataRelative.S_KEY] = self._resample_mask(
                instances[i].pred_densepose
            )
            dp_datas.append(DensePoseDataRelative(annotation))
        return DensePoseList(dp_datas, boxes_xyxy_abs, instances.image_size)

    def _sample(self, instance: Instances, bbox_xywh: IntTupleBox) -> Dict[str, List[Any]]:
        labels, dp_result = self._produce_labels_and_results(instance)
        keys = DensePoseDataRelative
        annotation = {key: [] for key in (keys.X_KEY, keys.Y_KEY, keys.U_KEY, keys.V_KEY, keys.I_KEY)}
        h, w = dp_result.shape[1:]
        for part_id in range(1, keys.N_PART_LABELS + 1):
            ys, xs = torch.nonzero(labels == part_id, as_tuple=True)
            # [n, k]: the n channels (U, V, confidences) of the k points of this part
            values = dp_result[:, ys, xs]
            count = min(self.count_per_class, values.shape[1])
            if count <= 0:
                continue
            index_sample = self._produce_index_sample(values, count)
            sampled_values = values[:, index_sample]
            annotation[keys.X_KEY].extend(((xs[index_sample] + 0.5) / w * 256.0).cpu().tolist())
            annotation[keys.Y_KEY].extend(((ys[index_sample] + 0.5) / h * 256.0).cpu().tolist())
            annotation[keys.U_KEY].extend(sampled_values[0].clamp(0, 1).cpu().tolist())
            annotation[keys.V_KEY].extend(sampled_values[1].clamp(0, 1).cpu().tolist())
            annotation[keys.I_KEY].extend([part_id] * count)
        return annotation

    def _produce_index_sample(self, values: torch.Tensor, count: int):
        """Indices along axis 1 of `values` ([n, k], 0 < count <= k) of the points to keep."""
        raise NotImplementedError

    _converter = ToChartResultConverter

    def _produce_labels_and_results(self, instance: Instances) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns labels [H, W] and the stacked U and V results [2, H, W]."""
        chart_result = self._converter.convert(instance.pred_densepose, instance.pred_boxes)
        return chart_result.labels.cpu(), chart_result.uv.cpu()

    def _resample_mask(self, output: Any) -> torch.Tensor:
        """Coarse segmentation annotation, int64 [MASK_SIZE, MASK_SIZE], from predictor output."""
        coarse = _resize_scores(output.coarse_segm).argmax(dim=1).long()
        fine = (_resize_scores(output.fine_segm).argmax(dim=1) * (coarse > 0).long()).squeeze().cpu()
        return _FINE_TO_COARSE_SEGMENTATION[fine]


class DensePoseUniformSampler(DensePoseBaseSampler):
    def _produce_index_sample(self, values: torch.Tensor, count: int):
        return random.sample(range(values.shape[1]), count)


class _ConfidenceBasedSampling:
    """
    Samples uniformly among the most confident points of a class: the best
    `min(search_count_multiplier * count, N)` or `min(max(search_proportion * N, count), N)`
    of its N points; at most one of the two may be given.
    """

    # row of `values` that holds the confidences, and whether larger values are better
    _confidence_row = 2
    _largest_is_best = False

    def _set_confidence_options(self, confidence_channel, search_count_multiplier, search_proportion):
        self.confidence_channel = confidence_channel
        self.search_count_multiplier = search_count_multiplier
        self.search_proportion = search_proportion
        assert (search_count_multiplier is None) or (search_proportion is None), (
            f"Cannot specify both search_count_multiplier (={search_count_multiplier})"
            f"and search_proportion (={search_proportion})"
        )

    def _produce_index_sample(self, values: torch.Tensor, count: int):
        k = values.shape[1]
        if k == count:
            return list(range(k))
        order = torch.sort(values[self._confidence_row])[1]
        if self.search_count_multiplier is not None:
            search_count = min(int(count * self.search_count_multiplier), k)
        elif self.search_proportion is not None:
            search_count = min(max(int(k * self.search_proportion), count), k)
        else:
            search_count = min(count, k)
        sample_from_top = random.sample(range(search_count), count)
        best = order[-search_count:] if self._largest_is_best else order[:search_count]
        return best[sample_from_top]


class DensePoseConfidenceBasedSampler(_ConfidenceBasedSampling, DensePoseBaseSampler):
    """`confidence_channel` is "sigma_2", "fine_segm_confidence" or "coarse_segm_confidence"."""

    _converter = ToChartResultConverterWithConfidences

    def __init__(
        self,
        confidence_channel: str,
        count_per_class: int = 8,
        search_count_multiplier: Optional[float] = None,
        search_proportion: Optional[float] = None,
    ):
        super().__init__(count_per_class)
        self._set_confidence_options(confidence_channel, search_count_multiplier, search_proportion)

    def _produce_labels_and_results(self, instance) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns labels [H, W] and U, V and the confidence channel stacked to [3, H, W]."""
        chart_result = self._converter.convert(instance.pred_densepose, instance.pred_boxes)
        dp_result = torch.cat(
            (chart_result.uv.cpu(), getattr(chart_result, self.confidence_channel)[None].cpu())
        )
        return chart_result.labels.cpu(), dp_result


class DensePoseCSEBaseSampler(DensePoseBaseSampler):
    def __init__(
        self,
        cfg: CfgNode,
        use_gt_categories: bool,
        embedder: torch.nn.Module,
        count_per_class: int = 8,
    ):
        super().__init__(count_per_class)
        self.embedder = embedder
        self.class_to_mesh_name = get_class_to_mesh_name_mapping(cfg)
        self.use_gt_categories = use_gt_categories

    def _sample(self, instance: Instances, bbox_xywh: IntTupleBox) -> Dict[str, List[Any]]:
        classes = instance.dataset_classes if self.use_gt_categories else instance.pred_classes
        mesh_name = self.class_to_mesh_name[classes.tolist()[0]]
        keys = DensePoseDataRelative
        annotation = {
            keys.X_KEY: [],
            keys.Y_KEY: [],
            keys.VERTEX_IDS_KEY: [],
            keys.MESH_NAME_KEY: mesh_name,
        }
        mask, embeddings, other_values = self._produce_mask_and_results(instance, bbox_xywh)
        ys, xs = torch.nonzero(mask, as_tuple=True)
        selected_embeddings = embeddings.permute(1, 2, 0)[ys, xs].cpu()
        values = other_values[:, ys, xs]
        count = min(self.count_per_class, values.shape[1])
        if count <= 0:
            return annotation

        index_sample = self._produce_index_sample(values, count)
        closest_vertices = squared_euclidean_distance_matrix(
            selected_embeddings[index_sample], self.embedder(mesh_name)
        ).argmin(dim=1)
        _, _, w, h = bbox_xywh
        annotation[keys.X_KEY].extend(((xs[index_sample] + 0.5) / w * 256.0).cpu().tolist())
        annotation[keys.Y_KEY].extend(((ys[index_sample] + 0.5) / h * 256.0).cpu().tolist())
        annotation[keys.VERTEX_IDS_KEY].extend(closest_vertices.cpu().tolist())
        return annotation

    def _produce_mask_and_results(
        self, instance: Instances, bbox_xywh: IntTupleBox
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the mask [H, W], embeddings [D, H, W] and further values [n, H, W] (n = 0)."""
        output = instance.pred_densepose
        _, _, w, h = bbox_xywh
        embeddings = F.interpolate(output.embedding, size=(h, w), mode="bilinear")[0]
        coarse_segm = F.interpolate(output.coarse_segm, size=(h, w), mode="bilinear")[0]
        other_values = torch.empty((0, h, w), device=output.embedding.device)
        return coarse_segm.argmax(0) > 0, embeddings, other_values

    def _resample_mask(self, output: Any) -> torch.Tensor:
        return _resize_scores(output.coarse_segm).argmax(dim=1).long().squeeze().cpu()


class DensePoseCSEUniformSampler(DensePoseCSEBaseSampler, DensePoseUniformSampler):
    pass


class DensePoseCSEConfidenceBasedSampler(_ConfidenceBasedSampling, DensePoseCSEBaseSampler):
    """`confidence_channel` is "coarse_segm_confidence"."""

    _confidence_row = 0
    _largest_is_best = True

    def __init__(
        self,
        cfg: CfgNode,
        use_gt_categories: bool,
        embedder: torch.nn.Module,
        confidence_channel: str,
        count_per_class: int = 8,
        search_count_multiplier: Optional[float] = None,
        search_proportion: Optional[float] = None,
    ):
        super().__init__(cfg, use_gt_categories, embedder, count_per_class)
        self._set_confidence_options(confidence_channel, search_count_multiplier, search_proportion)

    def _produce_mask_and_results(
        self, instance: Instances, bbox_xywh: IntTupleBox
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, w, h = bbox_xywh
        mask, embeddings, _ = super()._produce_mask_and_results(instance, bbox_xywh)
        confidence = getattr(instance.pred_densepose, self.confidence_channel)
        return mask, embeddings, F.interpolate(confidence, size=(h, w), mode="bilinear")[0].cpu()


class MaskFromDensePoseSampler:
    """Mask ground truth (BitMasks of the image size) from DensePose predictions."""

    def __call__(self, instances: Instances) -> BitMasks:
        return ToMaskConverter.convert(
            instances.pred_densepose, instances.pred_boxes, instances.image_size
        )


class PredictionToGroundTruthSampler:
    """Turns predictions into ground truth, field by field, with the registered samplers."""

    def __init__(self, dataset_name: str = ""):
        self.dataset_name = dataset_name
        # (prediction field, ground truth field or None) -> sampling function or None
        self._samplers = {}
        self.register_sampler("pred_boxes", "gt_boxes", None)
        self.register_sampler("pred_classes", "gt_classes", None)
        self.register_sampler("scores")

    def __call__(self, model_output: List[ModelOutput]) -> List[SampledData]:
        for output in model_output:
            instances: Instances = output["instances"]
            for (src, dst), func in self._samplers.items():
                if instances.has(src) and dst is not None:
                    instances.set(dst, instances.get(src) if func is None else func(instances))
            for src, dst in self._samplers:
                if src != dst and instances.has(src):
                    instances.remove(src)
            output["dataset"] = self.dataset_name
        return model_output

    def register_sampler(
        self,
        prediction_attr: str,
        gt_attr: Optional[str] = None,
        func: Optional[Callable[[Any], Any]] = None,
    ):
        """
        The prediction field is removed after sampling; `func` (a plain copy when None) gets
        the instances and its result is stored in `gt_attr`, when that is given.
        """
        self._samplers[(prediction_attr, gt_attr)] = func

    def remove_sampler(self, prediction_attr: str, gt_attr: Optional[str] = None):
        assert (prediction_attr, gt_attr) in self._samplers
        del self._samplers[(prediction_attr, gt_attr)]
