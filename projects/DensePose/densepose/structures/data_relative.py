import numpy as np
import torch
from fvcore.transforms.transform import HFlipTransform
from torch.nn import functional as F

from detectron2.data.transforms.transform import RotationTransform

from densepose.data.meshes.catalog import MeshCatalog
from densepose.structures.mesh import load_mesh_symmetry
from densepose.structures.transform_data import DensePoseTransformData


class DensePoseDataRelative:
    """
    DensePose annotations of one instance, relative to its bounding box (x0, y0, w, h):
        x, y - coordinates of the annotated points in [0, 255]; in the image they are
               x0 + x * w / 256 and y0 + y * h / 256
        i - body part labels 0, ..., 24 of the points
        u, v - coordinates of the points on their part, in [0, 1]
        vertex_ids, mesh_id - mesh vertex of each point (continuous surface embeddings)
        segm - 256 x 256 segmentation mask with values 0, ..., 14
    Of i, u, v, vertex_ids, mesh_id and segm, only what the annotation has is set.
    """

    X_KEY = "dp_x"
    Y_KEY = "dp_y"
    U_KEY = "dp_U"
    V_KEY = "dp_V"
    I_KEY = "dp_I"
    S_KEY = "dp_masks"
    VERTEX_IDS_KEY = "dp_vertex"
    MESH_NAME_KEY = "ref_model"
    # Number of body parts in segmentation masks
    N_BODY_PARTS = 14
    # Number of parts in point labels
    N_PART_LABELS = 24
    MASK_SIZE = 256

    _IUV_KEYS = [I_KEY, U_KEY, V_KEY]
    _CSE_KEYS = [VERTEX_IDS_KEY, MESH_NAME_KEY]

    def __init__(self, annotation, cleanup=False):
        """`cleanup` removes the DensePose keys from `annotation`."""
        cls = DensePoseDataRelative
        self.x = torch.as_tensor(annotation[cls.X_KEY])
        self.y = torch.as_tensor(annotation[cls.Y_KEY])
        if all(key in annotation for key in cls._IUV_KEYS):
            self.i = torch.as_tensor(annotation[cls.I_KEY])
            self.u = torch.as_tensor(annotation[cls.U_KEY])
            self.v = torch.as_tensor(annotation[cls.V_KEY])
        if all(key in annotation for key in cls._CSE_KEYS):
            self.vertex_ids = torch.as_tensor(annotation[cls.VERTEX_IDS_KEY], dtype=torch.long)
            self.mesh_id = MeshCatalog.get_mesh_id(annotation[cls.MESH_NAME_KEY])
        if cls.S_KEY in annotation:
            self.segm = cls.extract_segmentation_mask(annotation)
        self.device = torch.device("cpu")
        if cleanup:
            cls.cleanup_annotation(annotation)

    def to(self, device):
        if self.device == device:
            return self
        new_data = DensePoseDataRelative.__new__(DensePoseDataRelative)
        for attr in ["x", "y", "i", "u", "v", "vertex_ids", "segm"]:
            if hasattr(self, attr):
                setattr(new_data, attr, getattr(self, attr).to(device))
        if hasattr(self, "mesh_id"):
            new_data.mesh_id = self.mesh_id
        new_data.device = device
        return new_data

    @staticmethod
    def extract_segmentation_mask(annotation):
        """
        The "dp_masks" of the annotation as one mask: a tensor is returned as it is, an RLE
        gives a 0/1 mask, and of a list of RLEs, the i-th one (empty ones aside) is drawn
        with the value i + 1.
        """
        import pycocotools.mask as mask_utils

        poly_specs = annotation[DensePoseDataRelative.S_KEY]
        if isinstance(poly_specs, torch.Tensor):
            return poly_specs
        segm = torch.zeros((DensePoseDataRelative.MASK_SIZE,) * 2, dtype=torch.float32)
        if isinstance(poly_specs, dict):
            poly_specs = [poly_specs]
        for i, poly in enumerate(poly_specs):
            if poly:
                segm[mask_utils.decode(poly) > 0] = i + 1
        return segm

    @staticmethod
    def validate_annotation(annotation):
        """Returns (is valid, None or the reason why not)."""
        cls = DensePoseDataRelative
        for key in [cls.X_KEY, cls.Y_KEY]:
            if key not in annotation:
                return False, "no {key} data in the annotation".format(key=key)
        if not any(
            all(key in annotation for key in keys) for keys in (cls._IUV_KEYS, cls._CSE_KEYS)
        ):
            return (
                False,
                "expected either {} (IUV setting) or {} (CSE setting) annotations".format(
                    ", ".join(cls._IUV_KEYS), ", ".join(cls._CSE_KEYS)
                ),
            )
        return True, None

    @staticmethod
    def cleanup_annotation(annotation):
        cls = DensePoseDataRelative
        for key in [cls.X_KEY, cls.Y_KEY, cls.S_KEY] + cls._IUV_KEYS + cls._CSE_KEYS:
            if key in annotation:
                del annotation[key]

    def apply_transform(self, transforms, densepose_transform_data):
        """
        Applies, in place, the horizontal flips and rotations of the TransformList
        `transforms`; the other transforms keep box-relative data as it is.
        """
        self._transform_pts(transforms, densepose_transform_data)
        if hasattr(self, "segm"):
            self._transform_segm(transforms, densepose_transform_data)

    @staticmethod
    def _is_hflipped(transforms):
        # HFlipTransform is taken to be the only transform that flips.
        return sum(isinstance(t, HFlipTransform) for t in transforms.transforms) % 2 == 1

    def _transform_pts(self, transforms, dp_transform_data):
        if self._is_hflipped(transforms):
            self.x = self.MASK_SIZE - self.x
            if hasattr(self, "i"):
                self._flip_iuv_semantics(dp_transform_data)
            if hasattr(self, "vertex_ids"):
                self._flip_vertices()

        for t in transforms.transforms:
            if isinstance(t, RotationTransform):
                xy_scale = np.array((t.w, t.h)) / DensePoseDataRelative.MASK_SIZE
                xy = t.apply_coords(np.stack((self.x, self.y), axis=1) * xy_scale)
                self.x, self.y = torch.tensor(xy / xy_scale, dtype=self.x.dtype).T

    def _flip_iuv_semantics(self, dp_transform_data: DensePoseTransformData) -> None:
        i_old = self.i.clone()
        uv_symmetries = dp_transform_data.uv_symmetries
        pt_label_symmetries = dp_transform_data.point_label_symmetries
        for i in range(self.N_PART_LABELS):
            if i + 1 in i_old:
                points = i_old == i + 1
                if pt_label_symmetries[i + 1] != i + 1:
                    self.i[points] = pt_label_symmetries[i + 1]
                # The symmetry tables of a part are 256 x 256, indexed [v, u].
                u_loc = (self.u[points] * 255).long()
                v_loc = (self.v[points] * 255).long()
                self.u[points] = uv_symmetries["U_transforms"][i][v_loc, u_loc].to(
                    device=self.u.device
                )
                self.v[points] = uv_symmetries["V_transforms"][i][v_loc, u_loc].to(
                    device=self.v.device
                )

    def _flip_vertices(self):
        mesh_info = MeshCatalog[MeshCatalog.get_mesh_name(self.mesh_id)]
        mesh_symmetry = (
            load_mesh_symmetry(mesh_info.symmetry) if mesh_info.symmetry is not None else None
        )
        self.vertex_ids = mesh_symmetry["vertex_transforms"][self.vertex_ids]

    def _transform_segm(self, transforms, dp_transform_data):
        if self._is_hflipped(transforms):
            self.segm = torch.flip(self.segm, [1])
            self._flip_segm_semantics(dp_transform_data)

        for t in transforms.transforms:
            if isinstance(t, RotationTransform):
                self._transform_segm_rotation(t)

    def _flip_segm_semantics(self, dp_transform_data):
        old_segm = self.segm.clone()
        mask_label_symmetries = dp_transform_data.mask_label_symmetries
        for i in range(self.N_BODY_PARTS):
            if mask_label_symmetries[i + 1] != i + 1:
                self.segm[old_segm == i + 1] = mask_label_symmetries[i + 1]

    def _transform_segm_rotation(self, rotation):
        # The mask is rotated at the size of the image and brought back to MASK_SIZE.
        segm = F.interpolate(self.segm[None, None, :], (rotation.h, rotation.w)).numpy()
        segm = torch.tensor(rotation.apply_segmentation(segm[0, 0]))[None, None, :]
        self.segm = F.interpolate(segm, [DensePoseDataRelative.MASK_SIZE] * 2)[0, 0]
