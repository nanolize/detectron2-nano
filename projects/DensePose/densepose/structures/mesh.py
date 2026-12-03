import pickle
from functools import lru_cache
from typing import Dict, Optional
import torch

from detectron2.utils.file_io import PathManager

from densepose.data.meshes.catalog import MeshCatalog, MeshInfo


def _maybe_copy_to_device(attribute, device):
    return None if attribute is None else attribute.to(device)


class Mesh:
    def __init__(
        self,
        vertices: Optional[torch.Tensor] = None,
        faces: Optional[torch.Tensor] = None,
        geodists: Optional[torch.Tensor] = None,
        symmetry: Optional[Dict[str, torch.Tensor]] = None,
        texcoords: Optional[torch.Tensor] = None,
        mesh_info: Optional[MeshInfo] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            vertices: float32 [N, 3], coordinates in 3D
            faces: long [M, 3], the vertex indices of each triangle
            geodists: float32 [N, N], geodesic distances between vertices
            symmetry: "vertex_transforms" is a long tensor [N], the vertex that each vertex
                maps to under a horizontal flip
            texcoords: float32 [N, 2], normalized global UV of each vertex
            mesh_info: where to load from, on first use, what is not given
            device: by default that of the given tensors
        """
        self._vertices = vertices
        self._faces = faces
        self._geodists = geodists
        self._symmetry = symmetry
        self._texcoords = texcoords
        self.mesh_info = mesh_info
        self.device = device

        assert self._vertices is not None or self.mesh_info is not None

        tensors = [t for t in (vertices, faces, geodists, texcoords) if t is not None]
        if self.device is None:
            given = tensors + list((symmetry or {}).values())
            self.device = given[0].device if given else torch.device("cpu")

        assert all(t.device == self.device for t in tensors)
        if symmetry:
            assert all(t.device == self.device for t in symmetry.values())
        if texcoords is not None and vertices is not None:
            assert len(vertices) == len(texcoords)

    def to(self, device: torch.device):
        device_symmetry = self._symmetry
        if device_symmetry:
            device_symmetry = {key: value.to(device) for key, value in device_symmetry.items()}
        return Mesh(
            _maybe_copy_to_device(self._vertices, device),
            _maybe_copy_to_device(self._faces, device),
            _maybe_copy_to_device(self._geodists, device),
            device_symmetry,
            _maybe_copy_to_device(self._texcoords, device),
            self.mesh_info,
            device,
        )

    @property
    def vertices(self):
        if self._vertices is None and self.mesh_info is not None:
            self._vertices = load_mesh_data(self.mesh_info.data, "vertices", self.device)
        return self._vertices

    @property
    def faces(self):
        if self._faces is None and self.mesh_info is not None:
            self._faces = load_mesh_data(self.mesh_info.data, "faces", self.device)
        return self._faces

    @property
    def geodists(self):
        if self._geodists is None and self.mesh_info is not None:
            self._geodists = load_mesh_auxiliary_data(self.mesh_info.geodists, self.device)
        return self._geodists

    @property
    def symmetry(self):
        if self._symmetry is None and self.mesh_info is not None:
            self._symmetry = load_mesh_symmetry(self.mesh_info.symmetry, self.device)
        return self._symmetry

    @property
    def texcoords(self):
        if self._texcoords is None and self.mesh_info is not None:
            self._texcoords = load_mesh_auxiliary_data(self.mesh_info.texcoords, self.device)
        return self._texcoords

    def get_geodists(self):
        if self.geodists is None:
            self._geodists = self._compute_geodists()
        return self.geodists

    def _compute_geodists(self):
        # not implemented
        return None


def load_mesh_data(mesh_fpath: str, field: str, device: Optional[torch.device] = None):
    """`field`: "vertices" or "faces"; both load as float tensors."""
    with PathManager.open(mesh_fpath, "rb") as hFile:
        return torch.as_tensor(pickle.load(hFile)[field], dtype=torch.float).to(device)


def load_mesh_auxiliary_data(fpath: str, device: Optional[torch.device] = None):
    fpath_local = PathManager.get_local_path(fpath)
    with PathManager.open(fpath_local, "rb") as hFile:
        return torch.as_tensor(pickle.load(hFile), dtype=torch.float).to(device)


@lru_cache()
def load_mesh_symmetry(symmetry_fpath: str, device: Optional[torch.device] = None):
    with PathManager.open(symmetry_fpath, "rb") as hFile:
        symmetry_loaded = pickle.load(hFile)
    return {
        "vertex_transforms": torch.as_tensor(
            symmetry_loaded["vertex_transforms"], dtype=torch.long
        ).to(device),
    }


@lru_cache()
def create_mesh(mesh_name: str, device: Optional[torch.device] = None) -> Mesh:
    return Mesh(mesh_info=MeshCatalog[mesh_name], device=device)
