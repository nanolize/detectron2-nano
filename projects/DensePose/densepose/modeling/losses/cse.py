# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import random
from typing import Any, Dict, List, Tuple
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config.config import CfgNode
from detectron2.structures.instances import Instances

from densepose.data.meshes.catalog import MeshCatalog
from densepose.modeling.cse.utils import normalize_embeddings, squared_euclidean_distance_matrix
from densepose.structures.mesh import create_mesh

from .embed_utils import CseAnnotationsAccumulator, PackedCseAnnotations
from .segm import MaskOrSegmentationLoss, extract_data_for_mask_loss_from_matches
from .utils import (
    DENSEPOSE_LOSS_REGISTRY,
    BilinearInterpolationHelper,
    LossDict,
    extract_packed_annotations_from_matches,
    sample_random_indices,
)


def _fake_mesh_losses(embedder: nn.Module) -> List[torch.Tensor]:
    return [embedder(mesh_name).sum() * 0 for mesh_name in embedder.mesh_names]


class EmbeddingLoss:
    """
    Cross entropy over the vertices of a mesh at the annotated points: scores
    are negative squared distances between point and vertex embeddings.
    """

    def __init__(self, cfg: CfgNode):
        self.embdist_gauss_sigma = cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE.EMBEDDING_DIST_GAUSS_SIGMA

    def __call__(
        self,
        proposals_with_gt,
        densepose_predictor_outputs,
        packed_annotations: PackedCseAnnotations,
        interpolator: BilinearInterpolationHelper,
        embedder: nn.Module,
    ) -> Dict[str, torch.Tensor]:
        """Returns {mesh name: loss} for all meshes of the embedder."""
        losses = {}
        point_embeddings = interpolator.extract_all_channels_at_points(
            densepose_predictor_outputs.embedding
        )
        for mesh_id_tensor in packed_annotations.vertex_mesh_ids_gt.unique():
            mesh_id = mesh_id_tensor.item()
            mesh_name = MeshCatalog.get_mesh_name(mesh_id)
            j_valid = interpolator.j_valid * (packed_annotations.vertex_mesh_ids_gt == mesh_id)
            if not torch.any(j_valid):
                continue
            scores = squared_euclidean_distance_matrix(
                normalize_embeddings(point_embeddings[j_valid, :]), embedder(mesh_name)
            ) / (-self.embdist_gauss_sigma)
            losses[mesh_name] = self._loss_from_scores(
                scores, packed_annotations.vertex_ids_gt[j_valid], mesh_name
            )

        for mesh_name in embedder.mesh_names:
            if mesh_name not in losses:
                losses[mesh_name] = self.fake_value(
                    densepose_predictor_outputs, embedder, mesh_name
                )
        return losses

    def _loss_from_scores(self, scores, vertex_ids, mesh_name):
        return F.cross_entropy(scores, vertex_ids, ignore_index=-1)

    def fake_values(self, densepose_predictor_outputs, embedder: nn.Module):
        return {
            mesh_name: self.fake_value(densepose_predictor_outputs, embedder, mesh_name)
            for mesh_name in embedder.mesh_names
        }

    def fake_value(self, densepose_predictor_outputs, embedder: nn.Module, mesh_name: str):
        return densepose_predictor_outputs.embedding.sum() * 0 + embedder(mesh_name).sum() * 0


class SoftEmbeddingLoss(EmbeddingLoss):
    """The target is the softmax of negative geodesic distances to the annotated vertex."""

    def __init__(self, cfg: CfgNode):
        super().__init__(cfg)
        self.geodist_gauss_sigma = cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE.GEODESIC_DIST_GAUSS_SIGMA

    def _loss_from_scores(self, scores, vertex_ids, mesh_name):
        mesh = create_mesh(mesh_name, scores.device)
        targets = F.softmax(mesh.geodists[vertex_ids] / (-self.geodist_gauss_sigma), dim=1)
        return (-targets * F.log_softmax(scores, dim=1)).sum(1).mean()


class PixToShapeCycleLoss(nn.Module):
    def __init__(self, cfg: CfgNode):
        super().__init__()
        cse_cfg = cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE
        loss_cfg = cse_cfg.PIX_TO_SHAPE_CYCLE_LOSS
        self.shape_names = list(cse_cfg.EMBEDDERS.keys())
        self.embed_size = cse_cfg.EMBED_SIZE
        self.norm_p = loss_cfg.NORM_P
        self.use_all_meshes_not_gt_only = loss_cfg.USE_ALL_MESHES_NOT_GT_ONLY
        self.num_pixels_to_sample = loss_cfg.NUM_PIXELS_TO_SAMPLE
        self.pix_sigma = loss_cfg.PIXEL_SIGMA
        self.temperature_pix_to_vertex = loss_cfg.TEMPERATURE_PIXEL_TO_VERTEX
        self.temperature_vertex_to_pix = loss_cfg.TEMPERATURE_VERTEX_TO_PIXEL
        # squared distances between the pixels of the S x S outputs, [S * S, S * S]
        size = cfg.MODEL.ROI_DENSEPOSE_HEAD.HEATMAP_SIZE
        pixels = torch.cartesian_prod(torch.arange(size), torch.arange(size)).float()
        self.pixel_dists = squared_euclidean_distance_matrix(pixels, pixels)

    def forward(
        self,
        proposals_with_gt,
        densepose_predictor_outputs,
        packed_annotations: PackedCseAnnotations,
        embedder: nn.Module,
    ):
        pix_embeds = densepose_predictor_outputs.embedding
        if self.pixel_dists.device != pix_embeds.device:
            self.pixel_dists = self.pixel_dists.to(device=pix_embeds.device)
        with torch.no_grad():
            mask_loss_data = extract_data_for_mask_loss_from_matches(
                proposals_with_gt, densepose_predictor_outputs.coarse_segm
            )
        masks_gt = mask_loss_data.masks_gt.long()
        assert len(pix_embeds) == len(masks_gt), (
            f"Number of instances with embeddings {len(pix_embeds)} != "
            f"number of instances with GT masks {len(masks_gt)}"
        )
        mesh_names = (
            self.shape_names
            if self.use_all_meshes_not_gt_only
            else [
                MeshCatalog.get_mesh_name(mesh_id.item())
                for mesh_id in packed_annotations.vertex_mesh_ids_gt.unique()
            ]
        )
        vertex_embeddings = [embedder(mesh_name) for mesh_name in mesh_names]
        losses = []
        for pixel_embeddings, mask_gt in zip(pix_embeds, masks_gt):
            for mesh_vertex_embeddings in vertex_embeddings:
                pixel_indices = mask_gt.reshape((-1,)).nonzero(as_tuple=True)[0]
                sampled = sample_random_indices(
                    len(pixel_indices), self.num_pixels_to_sample, mask_gt.device
                )
                if sampled is not None:
                    pixel_indices = pixel_indices[sampled]
                pixel_dists = self.pixel_dists.to(pixel_embeddings.device)[
                    pixel_indices[:, None], pixel_indices
                ]
                pixel_embeddings_sampled = normalize_embeddings(
                    pixel_embeddings.reshape((self.embed_size, -1))[:, pixel_indices].T
                )
                sim_matrix = pixel_embeddings_sampled.mm(mesh_vertex_embeddings.T)
                c_pix_vertex = F.softmax(sim_matrix / self.temperature_pix_to_vertex, dim=1)
                c_vertex_pix = F.softmax(sim_matrix.T / self.temperature_vertex_to_pix, dim=1)
                c_cycle = c_pix_vertex.mm(c_vertex_pix)
                losses.append(torch.norm(pixel_dists * c_cycle, p=self.norm_p))

        if len(losses) == 0:
            return pix_embeds.sum() * 0
        return torch.stack(losses, dim=0).mean()

    def fake_value(self, densepose_predictor_outputs, embedder: nn.Module):
        losses = _fake_mesh_losses(embedder)
        losses.append(densepose_predictor_outputs.embedding.sum() * 0)
        return torch.mean(torch.stack(losses))


class ShapeToShapeCycleLoss(nn.Module):
    """
    After "Mapping in a Cycle: Sinkhorn Regularized Unsupervised Learning for
    Point Cloud Shapes". Each call takes the next of the shuffled mesh pairs.
    """

    def __init__(self, cfg: CfgNode):
        super().__init__()
        cse_cfg = cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE
        self.shape_names = list(cse_cfg.EMBEDDERS.keys())
        self.all_shape_pairs = [
            (x, y) for i, x in enumerate(self.shape_names) for y in self.shape_names[i + 1 :]
        ]
        random.shuffle(self.all_shape_pairs)
        self.cur_pos = 0
        self.norm_p = cse_cfg.SHAPE_TO_SHAPE_CYCLE_LOSS.NORM_P
        self.temperature = cse_cfg.SHAPE_TO_SHAPE_CYCLE_LOSS.TEMPERATURE
        self.max_num_vertices = cse_cfg.SHAPE_TO_SHAPE_CYCLE_LOSS.MAX_NUM_VERTICES

    def _sample_random_pair(self) -> Tuple[str, str]:
        if self.cur_pos >= len(self.all_shape_pairs):
            random.shuffle(self.all_shape_pairs)
            self.cur_pos = 0
        shape_pair = self.all_shape_pairs[self.cur_pos]
        self.cur_pos += 1
        return shape_pair

    def forward(self, embedder: nn.Module):
        return self._forward_one_pair(embedder, *self._sample_random_pair())

    def fake_value(self, embedder: nn.Module):
        return torch.mean(torch.stack(_fake_mesh_losses(embedder)))

    def _get_embeddings_and_geodists_for_mesh(
        self, embedder: nn.Module, mesh_name: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns [N, D] and [N, N] for at most `max_num_vertices` random vertices."""
        embeddings = embedder(mesh_name)
        indices = sample_random_indices(
            embeddings.shape[0], self.max_num_vertices, embeddings.device
        )
        geodists = create_mesh(mesh_name, embeddings.device).geodists
        if indices is not None:
            embeddings = embeddings[indices]
            geodists = geodists[indices[:, None], indices]
        return embeddings, geodists

    def _forward_one_pair(
        self, embedder: nn.Module, mesh_name_1: str, mesh_name_2: str
    ) -> torch.Tensor:
        embeddings_1, geodists_1 = self._get_embeddings_and_geodists_for_mesh(embedder, mesh_name_1)
        embeddings_2, geodists_2 = self._get_embeddings_and_geodists_for_mesh(embedder, mesh_name_2)
        sim_matrix_12 = embeddings_1.mm(embeddings_2.T)

        c_12 = F.softmax(sim_matrix_12 / self.temperature, dim=1)
        c_21 = F.softmax(sim_matrix_12.T / self.temperature, dim=1)
        loss_cycle_11 = torch.norm(geodists_1 * c_12.mm(c_21), p=self.norm_p)
        loss_cycle_22 = torch.norm(geodists_2 * c_21.mm(c_12), p=self.norm_p)
        return loss_cycle_11 + loss_cycle_22


@DENSEPOSE_LOSS_REGISTRY.register()
class DensePoseCseLoss:
    _EMBED_LOSS_REGISTRY = {
        EmbeddingLoss.__name__: EmbeddingLoss,
        SoftEmbeddingLoss.__name__: SoftEmbeddingLoss,
    }

    def __init__(self, cfg: CfgNode):
        cse_cfg = cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE
        self.w_segm = cfg.MODEL.ROI_DENSEPOSE_HEAD.INDEX_WEIGHTS
        self.w_embed = cse_cfg.EMBED_LOSS_WEIGHT
        self.segm_loss = MaskOrSegmentationLoss(cfg)
        self.embed_loss = DensePoseCseLoss.create_embed_loss(cfg)
        self.do_shape2shape = cse_cfg.SHAPE_TO_SHAPE_CYCLE_LOSS.ENABLED
        if self.do_shape2shape:
            self.w_shape2shape = cse_cfg.SHAPE_TO_SHAPE_CYCLE_LOSS.WEIGHT
            self.shape2shape_loss = ShapeToShapeCycleLoss(cfg)
        self.do_pix2shape = cse_cfg.PIX_TO_SHAPE_CYCLE_LOSS.ENABLED
        if self.do_pix2shape:
            self.w_pix2shape = cse_cfg.PIX_TO_SHAPE_CYCLE_LOSS.WEIGHT
            self.pix2shape_loss = PixToShapeCycleLoss(cfg)

    @classmethod
    def create_embed_loss(cls, cfg: CfgNode):
        return cls._EMBED_LOSS_REGISTRY[cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE.EMBED_LOSS_NAME](cfg)

    def __call__(
        self,
        proposals_with_gt: List[Instances],
        densepose_predictor_outputs: Any,
        embedder: nn.Module,
    ) -> LossDict:
        if not len(proposals_with_gt):
            return self.produce_fake_losses(densepose_predictor_outputs, embedder)
        packed_annotations = extract_packed_annotations_from_matches(
            proposals_with_gt, CseAnnotationsAccumulator()
        )
        if packed_annotations is None:
            return self.produce_fake_losses(densepose_predictor_outputs, embedder)
        h, w = densepose_predictor_outputs.embedding.shape[2:]
        interpolator = BilinearInterpolationHelper.from_matches(packed_annotations, (h, w))
        embed_losses = self.embed_loss(
            proposals_with_gt,
            densepose_predictor_outputs,
            packed_annotations,
            interpolator,
            embedder,
        )
        losses = {
            "loss_densepose_S": self.w_segm
            * self.segm_loss(proposals_with_gt, densepose_predictor_outputs, packed_annotations)
        }
        for mesh_name, loss in embed_losses.items():
            losses[f"loss_densepose_E{mesh_name}"] = self.w_embed * loss
        if self.do_shape2shape:
            losses["loss_shape2shape"] = self.w_shape2shape * self.shape2shape_loss(embedder)
        if self.do_pix2shape:
            losses["loss_pix2shape"] = self.w_pix2shape * self.pix2shape_loss(
                proposals_with_gt, densepose_predictor_outputs, packed_annotations, embedder
            )
        return losses

    def produce_fake_losses(
        self, densepose_predictor_outputs: Any, embedder: nn.Module
    ) -> LossDict:
        losses = {"loss_densepose_S": self.segm_loss.fake_value(densepose_predictor_outputs)}
        fake_embed_losses = self.embed_loss.fake_values(
            densepose_predictor_outputs, embedder=embedder
        )
        for mesh_name, loss in fake_embed_losses.items():
            losses[f"loss_densepose_E{mesh_name}"] = loss
        if self.do_shape2shape:
            losses["loss_shape2shape"] = self.shape2shape_loss.fake_value(embedder)
        if self.do_pix2shape:
            losses["loss_pix2shape"] = self.pix2shape_loss.fake_value(
                densepose_predictor_outputs, embedder
            )
        return losses
