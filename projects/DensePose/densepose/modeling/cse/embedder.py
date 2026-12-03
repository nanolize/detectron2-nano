# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import logging
import numpy as np
import pickle
from enum import Enum
from typing import Optional
import torch
from torch import nn

from detectron2.config.config import CfgNode
from detectron2.utils.file_io import PathManager

from .utils import normalize_embeddings


class _VertexEmbedder(nn.Module):
    # names of the parameters and buffers that `load` reads from a pickled dict
    data_names = ()

    @torch.no_grad()
    def reset_parameters(self):
        for name in self.data_names:
            getattr(self, name).zero_()

    @torch.no_grad()
    def load(self, fpath: str):
        with PathManager.open(fpath, "rb") as f:
            data = pickle.load(f)
        for name in self.data_names:
            if name in data:
                tensor = getattr(self, name)
                tensor.copy_(torch.tensor(data[name]).float().to(device=tensor.device))


class VertexDirectEmbedder(_VertexEmbedder):
    data_names = ("embeddings",)

    def __init__(self, num_vertices: int, embed_dim: int):
        super().__init__()
        self.embeddings = nn.Parameter(torch.zeros(num_vertices, embed_dim))

    def forward(self) -> torch.Tensor:
        return normalize_embeddings(self.embeddings)


class VertexFeatureEmbedder(_VertexEmbedder):
    """Embeddings [N, D] are vertex features [N, K] times a learned map [K, D]."""

    data_names = ("features", "embeddings")

    def __init__(
        self, num_vertices: int, feature_dim: int, embed_dim: int, train_features: bool = False
    ):
        super().__init__()
        features = torch.zeros(num_vertices, feature_dim)
        if train_features:
            self.features = nn.Parameter(features)
        else:
            self.register_buffer("features", features)
        self.embeddings = nn.Parameter(torch.zeros(feature_dim, embed_dim))

    def forward(self) -> torch.Tensor:
        return normalize_embeddings(torch.mm(self.features, self.embeddings))


class EmbedderType(Enum):
    VERTEX_DIRECT = "vertex_direct"
    VERTEX_FEATURE = "vertex_feature"


def create_embedder(embedder_spec: CfgNode, embedder_dim: int) -> nn.Module:
    embedder_type = EmbedderType(embedder_spec.TYPE)
    if embedder_type == EmbedderType.VERTEX_DIRECT:
        embedder = VertexDirectEmbedder(
            num_vertices=embedder_spec.NUM_VERTICES, embed_dim=embedder_dim
        )
    else:
        embedder = VertexFeatureEmbedder(
            num_vertices=embedder_spec.NUM_VERTICES,
            feature_dim=embedder_spec.FEATURE_DIM,
            embed_dim=embedder_dim,
            train_features=embedder_spec.FEATURES_TRAINABLE,
        )
    if embedder_spec.INIT_FILE != "":
        embedder.load(embedder_spec.INIT_FILE)
    if not embedder_spec.IS_TRAINABLE:
        embedder.requires_grad_(False)
    return embedder


class Embedder(nn.Module):
    """Called with a mesh name, returns the vertex embeddings [N, D] of that mesh."""

    DEFAULT_MODEL_CHECKPOINT_PREFIX = "roi_heads.embedder."

    def __init__(self, cfg: CfgNode):
        super().__init__()
        self.mesh_names = set()
        embedder_dim = cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE.EMBED_SIZE
        logger = logging.getLogger(__name__)
        for mesh_name, embedder_spec in cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE.EMBEDDERS.items():
            logger.info(f"Adding embedder embedder_{mesh_name} with spec {embedder_spec}")
            self.add_module(f"embedder_{mesh_name}", create_embedder(embedder_spec, embedder_dim))
            self.mesh_names.add(mesh_name)
        if cfg.MODEL.WEIGHTS != "":
            self.load_from_model_checkpoint(cfg.MODEL.WEIGHTS)

    def load_from_model_checkpoint(self, fpath: str, prefix: Optional[str] = None):
        if prefix is None:
            prefix = Embedder.DEFAULT_MODEL_CHECKPOINT_PREFIX
        with PathManager.open(fpath, "rb") as f:
            if fpath.endswith(".pkl"):
                state_dict = pickle.load(f, encoding="latin1")
            else:
                state_dict = torch.load(f, map_location=torch.device("cpu"))
        if state_dict is not None and "model" in state_dict:
            own_state = {
                key[len(prefix) :]: (
                    torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                )
                for key, value in state_dict["model"].items()
                if key.startswith(prefix)
            }
            # not strict, so that a model can be finetuned on other meshes
            self.load_state_dict(own_state, strict=False)

    def forward(self, mesh_name: str) -> torch.Tensor:
        return getattr(self, f"embedder_{mesh_name}")()

    def has_embeddings(self, mesh_name: str) -> bool:
        return hasattr(self, f"embedder_{mesh_name}")
