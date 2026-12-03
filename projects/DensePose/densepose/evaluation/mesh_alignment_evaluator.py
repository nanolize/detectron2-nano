# Copyright (c) Facebook, Inc. and its affiliates.
import json
import logging
from typing import List, Optional
import torch
from torch import nn

from detectron2.utils.file_io import PathManager

from densepose.structures.mesh import create_mesh

_KEYVERTICES_URL = "https://dl.fbaipublicfiles.com/densepose/data/cse/mesh_keyvertices_v0.json"
# normalization distance of the GPS score
_GPS_SIGMA = 0.255


class MeshAlignmentEvaluator:
    def __init__(self, embedder: nn.Module, mesh_names: Optional[List[str]]):
        self.embedder = embedder
        self.mesh_names = mesh_names if mesh_names else embedder.mesh_names
        self.logger = logging.getLogger(__name__)
        with PathManager.open(_KEYVERTICES_URL, "r") as f:
            self.mesh_keyvertices = json.load(f)

    def evaluate(self):
        """
        Matches the key vertices of each mesh to the most similar vertices of
        every other mesh. Returns the mean geodesic error to the key vertices
        there, the mean GPS and {"GE" | "GPS": {mesh name: value}}.
        """
        ge_per_mesh = {}
        gps_per_mesh = {}
        for name_1 in self.mesh_names:
            errors = []
            scores = []
            embeddings_1 = self.embedder(name_1)
            keyvertices_1 = self.mesh_keyvertices[name_1]
            for name_2 in self.mesh_names:
                if name_1 == name_2:
                    continue
                embeddings_2 = self.embedder(name_2)
                keyvertices_2 = self.mesh_keyvertices[name_2]
                similarity = embeddings_1[list(keyvertices_1.values())].mm(embeddings_2.T)
                geodists = create_mesh(name_2, embeddings_2.device).geodists[
                    similarity.argmax(axis=1), [keyvertices_2[key] for key in keyvertices_1]
                ]
                errors.append(geodists.mean().item())
                scores.append((-(geodists**2) / (2 * _GPS_SIGMA**2)).exp().mean().item())
            ge_per_mesh[name_1] = torch.as_tensor(errors).mean().item()
            gps_per_mesh[name_1] = torch.as_tensor(scores).mean().item()
        return (
            torch.as_tensor(list(ge_per_mesh.values())).mean().item(),
            torch.as_tensor(list(gps_per_mesh.values())).mean().item(),
            {"GE": ge_per_mesh, "GPS": gps_per_mesh},
        )
