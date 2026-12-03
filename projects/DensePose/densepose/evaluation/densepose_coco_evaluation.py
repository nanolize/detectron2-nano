# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Follows the evaluation protocol and interface of COCOeval from the Microsoft
# COCO Toolbox (Piotr Dollar and Tsung-Yi Lin, 2015, Simplified BSD License),
# extended with DensePose evaluation.
import copy
import datetime
import logging
import numpy as np
import pickle
import time
from collections import defaultdict
from enum import Enum
from typing import Any, Dict
import scipy.spatial.distance as ssd
import torch
import torch.nn.functional as F
from pycocotools import mask as maskUtils
from scipy.io import loadmat
from scipy.ndimage import zoom as spzoom

from detectron2.utils.file_io import PathManager

from densepose.converters.to_chart_result import resample_uv_tensors_to_bbox
from densepose.converters.to_mask import (
    resample_coarse_segm_tensor_to_bbox,
    resample_fine_and_coarse_segm_tensors_to_bbox,
)
from densepose.modeling.cse.utils import squared_euclidean_distance_matrix
from densepose.structures.data_relative import DensePoseDataRelative
from densepose.structures.mesh import create_mesh

logger = logging.getLogger(__name__)

_DATA_URL = "https://dl.fbaipublicfiles.com/densepose/data/"
_KEYPOINT_SIGMAS = (
    np.array([0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72]
             + [0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89]) / 10.0
)


def _fortran_uint8(mask):
    return np.require(np.asarray(mask), dtype=np.uint8, requirements=["F"])


class DensePoseEvalMode(str, Enum):
    # score = sqrt(GPS * mask IoU)
    GPSM = "gpsm"
    # score = geodesic point similarity
    GPS = "gps"
    # score = mask IoU
    IOU = "iou"


class DensePoseDataMode(str, Enum):
    # which of the labels I and the coordinates U, V are estimated (DT),
    # taken from the ground truth (GT) or set to 0
    IUV_DT = "iuvdt"
    IUV_GT = "iuvgt"
    I_GT_UV_0 = "igtuv0"
    I_GT_UV_DT = "igtuvdt"
    I_DT_UV_0 = "idtuv0"


class Params:
    def __init__(self, iouType="segm"):
        if iouType not in ("segm", "bbox", "keypoints", "densepose"):
            raise Exception("iouType not supported")
        self.imgIds = []
        self.catIds = []
        self.iouThrs = np.linspace(0.5, 0.95, 10, endpoint=True)
        self.recThrs = np.linspace(0.0, 1.00, 101, endpoint=True)
        # [min area, max area] and the label of each area range
        if iouType in ("segm", "bbox"):
            self.maxDets = [1, 10, 100]
            self.areaRng = [[0**2, 1e5**2], [0**2, 32**2], [32**2, 96**2], [96**2, 1e5**2]]
            self.areaRngLbl = ["all", "small", "medium", "large"]
        else:
            self.maxDets = [20]
            self.areaRng = [[0**2, 1e5**2], [32**2, 96**2], [96**2, 1e5**2]]
            self.areaRngLbl = ["all", "medium", "large"]
        self.useCats = 1
        self.iouType = iouType
        # deprecated: 1 stands for iouType "segm", any other value but None for "bbox"
        self.useSegm = None


class DensePoseCocoEval:
    """
    Used like COCOeval: set `params`, then `evaluate()`, `accumulate()` and
    `summarize()`, which fill `evalImgs`, `eval` and `stats`. iouType
    "densepose" scores a detection against a ground truth by `dpEvalMode`.
    """

    def __init__(
        self,
        cocoGt=None,
        cocoDt=None,
        iouType: str = "densepose",
        multi_storage=None,
        embedder=None,
        dpEvalMode: DensePoseEvalMode = DensePoseEvalMode.GPS,
        dpDataMode: DensePoseDataMode = DensePoseDataMode.IUV_DT,
    ):
        self.cocoGt = cocoGt
        self.cocoDt = cocoDt
        self.multi_storage = multi_storage
        self.embedder = embedder
        self._dpEvalMode = dpEvalMode
        self._dpDataMode = dpDataMode
        self.evalImgs = defaultdict(list)
        self.eval = {}
        self._gts = defaultdict(list)
        self._dts = defaultdict(list)
        self.params = Params(iouType=iouType)
        self._paramsEval = {}
        self.stats = []
        self.ious = {}
        if cocoGt is not None:
            self.params.imgIds = sorted(cocoGt.getImgIds())
            self.params.catIds = sorted(cocoGt.getCatIds())
        # an annotation is dropped when the ignore region of its image covers this share of
        # its box, or has this IoU with its DensePose mask
        self.ignoreThrBB = 0.7
        self.ignoreThrUV = 0.9

    def _loadGEval(self):
        smpl_subdiv = loadmat(PathManager.get_local_path(_DATA_URL + "SMPL_subdiv.mat"))
        pdist_transform = loadmat(
            PathManager.get_local_path(_DATA_URL + "SMPL_SUBDIV_TRANSFORM.mat")
        )
        pdist_matrix_fpath = PathManager.get_local_path(
            _DATA_URL + "Pdist_matrix.pkl", timeout_sec=120
        )
        # maps a 1-based vertex of the subdivided mesh to a 1-based vertex of the SMPL mesh
        self.PDIST_transform = pdist_transform["index"].squeeze()
        uv = np.array([smpl_subdiv["U_subdiv"], smpl_subdiv["V_subdiv"]]).squeeze()
        part_ids = smpl_subdiv["Part_ID_subdiv"].squeeze()
        vertex_ids = np.arange(uv.shape[1]) + 1
        # for each of the 24 parts, the UV [2, N] and the 1-based ids of its vertices
        self.Part_UVs = [uv[:, part_ids == part] for part in range(1, 25)]
        self.Part_ClosestVertInds = [vertex_ids[part_ids == part] for part in range(1, 25)]
        with open(pdist_matrix_fpath, "rb") as f:
            # geodesic distances of the SMPL vertex pairs, as a condensed lower triangle
            self.Pdist_matrix = pickle.load(f, encoding="latin1")["Pdist_matrix"]
        self.Part_ids = np.array(part_ids)
        # mean geodesic distance of each coarse part, and the coarse part of each fine part
        self.Mean_Distances = np.array([0, 0.351, 0.107, 0.126, 0.237, 0.173, 0.142, 0.128, 0.150])
        self.CoarseParts = np.array(
            [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8]
        )

    def _ignore_region(self, iid):
        img = self.cocoGt.imgs[iid]
        if not img.get("ignore_regions_x"):
            return None
        polygons = [
            [v for xy in zip(xs, ys) for v in xy]
            for xs, ys in zip(img["ignore_regions_x"], img["ignore_regions_y"])
        ]
        rles = maskUtils.frPyObjects(polygons, img["height"], img["width"])
        return maskUtils.decode(maskUtils.merge(rles))

    def _outside_ignore_region(self, ann, region):
        if region is None:
            return True
        bb = np.array(ann["bbox"]).astype(int)
        if bb[2] * bb[3] == 0:
            return False
        x2 = min(bb[0] + bb[2], region.shape[1])
        y2 = min(bb[1] + bb[3], region.shape[0])
        crop = region[bb[1] : y2, bb[0] : x2]
        if crop.sum() == 0:
            return True
        if "densepose" not in ann:
            return crop.sum() / bb[2] / bb[3] < self.ignoreThrBB
        mask = maskUtils.encode(_fortran_uint8(self._extract_mask(ann) > 0))
        ignored = maskUtils.encode(np.require(crop, requirements=["F"]))
        return maskUtils.iou([mask], [ignored], [1])[0] < self.ignoreThrUV

    def _prepare(self):
        """Fills `_gts` and `_dts`, the annotations by (image id, category id)."""
        p = self.params
        query = {"imgIds": p.imgIds}
        if p.useCats:
            query["catIds"] = p.catIds
        gts = self.cocoGt.loadAnns(self.cocoGt.getAnnIds(**query))
        dts = self.cocoDt.loadAnns(self.cocoDt.getAnnIds(**query))

        self.size_mapping = {
            img["id"]: [img["height"], img["width"]] for img in self.cocoGt.loadImgs(p.imgIds)
        }

        if p.iouType == "densepose":
            self._loadGEval()

        if p.iouType == "segm":
            for anns, coco in ((gts, self.cocoGt), (dts, self.cocoDt)):
                for ann in anns:
                    # an empty polygon list, as PoseTrack has them, is no segmentation
                    segm = ann["segmentation"]
                    empty = type(segm) is list and len(segm) == 0
                    ann["segmentation"] = None if empty else coco.annToRLE(ann)

        for gt in gts:
            gt["ignore"] = "iscrowd" in gt and gt["iscrowd"]
            if p.iouType == "keypoints":
                gt["ignore"] = (gt["num_keypoints"] == 0) or gt["ignore"]
            if p.iouType == "densepose":
                gt["ignore"] = "dp_x" not in gt
            if p.iouType == "segm":
                gt["ignore"] = gt["segmentation"] is None

        self._gts = defaultdict(list)
        self._dts = defaultdict(list)
        self._igrgns = {}
        for gt in gts:
            iid = gt["image_id"]
            if iid not in self._igrgns:
                self._igrgns[iid] = self._ignore_region(iid)
            if self._outside_ignore_region(gt, self._igrgns[iid]):
                self._gts[iid, gt["category_id"]].append(gt)
        for dt in dts:
            iid = dt["image_id"]
            if iid not in self._igrgns or self._outside_ignore_region(dt, self._igrgns[iid]):
                self._dts[iid, dt["category_id"]].append(dt)

        self.evalImgs = defaultdict(list)
        self.eval = {}

    def evaluate(self):
        """Evaluates every image, category and area range into the list `evalImgs`."""
        tic = time.time()
        logger.info("Running per image DensePose evaluation... {}".format(self.params.iouType))
        p = self.params
        if p.useSegm is not None:
            p.iouType = "segm" if p.useSegm == 1 else "bbox"
            logger.info("useSegm (deprecated) is not None. Running DensePose evaluation")
        p.imgIds = list(np.unique(p.imgIds))
        if p.useCats:
            p.catIds = list(np.unique(p.catIds))
        p.maxDets = sorted(p.maxDets)

        self._prepare()
        catIds = p.catIds if p.useCats else [-1]
        keys = [(imgId, catId) for imgId in p.imgIds for catId in catIds]

        if p.iouType in ["segm", "bbox"]:
            computeIoU = self.computeIoU
        elif p.iouType == "keypoints":
            computeIoU = self.computeOks
        elif p.iouType == "densepose":
            computeIoU = self.computeOgps
            if self._dpEvalMode in (DensePoseEvalMode.GPSM, DensePoseEvalMode.IOU):
                self.real_ious = {key: self.computeDPIoU(*key) for key in keys}

        self.ious = {key: computeIoU(*key) for key in keys}

        maxDet = p.maxDets[-1]
        self.evalImgs = [
            self.evaluateImg(imgId, catId, areaRng, maxDet)
            for catId in catIds
            for areaRng in p.areaRng
            for imgId in p.imgIds
        ]
        self._paramsEval = copy.deepcopy(self.params)
        logger.info("DensePose evaluation DONE (t={:0.2f}s).".format(time.time() - tic))

    def _anns(self, imgId, catId):
        p = self.params
        if p.useCats:
            return self._gts[imgId, catId], self._dts[imgId, catId]
        return (
            [ann for cId in p.catIds for ann in self._gts[imgId, cId]],
            [ann for cId in p.catIds for ann in self._dts[imgId, cId]],
        )

    def _best_dets(self, dts):
        order = np.argsort([-d["score"] for d in dts], kind="mergesort")
        return [dts[i] for i in order[: self.params.maxDets[-1]]]

    def _rle_on_image(self, mask, imgId, ann):
        """RLE of an image sized mask that holds the box sized `mask` (or nothing) at the box."""
        x, y, w, h = np.array(ann["bbox"])
        im_h, im_w = self.size_mapping[imgId]
        im_mask = np.zeros((im_h, im_w), dtype=np.uint8)
        if mask is not None:
            x0 = max(int(x), 0)
            x1 = min(int(x + w), im_w, int(x) + mask.shape[1])
            y0 = max(int(y), 0)
            y1 = min(int(y + h), im_h, int(y) + mask.shape[0])
            y = int(y)
            x = int(x)
            im_mask[y0:y1, x0:x1] = mask[y0 - y : y1 - y, x0 - x : x1 - x]
        im_mask = _fortran_uint8(im_mask > 0)
        return maskUtils.encode(np.array(im_mask[:, :, np.newaxis], order="F"))[0]

    def _gt_rle(self, imgId, gt):
        im_h, im_w = self.size_mapping[imgId]
        if DensePoseDataRelative.S_KEY in gt:
            # union of the (at most 14) part masks, which are given at 256 x 256 for the box
            mask = np.zeros([256, 256])
            for part_rle in gt[DensePoseDataRelative.S_KEY][:14]:
                if part_rle:
                    mask[maskUtils.decode(part_rle) > 0] = 1.0
            _, _, w, h = gt["bbox"]
            scale = float(max(h, 1)) / mask.shape[0], float(max(w, 1)) / mask.shape[1]
            mask = spzoom(mask, scale, order=1, prefilter=False)
            return self._rle_on_image(np.array(mask > 0.5, dtype=np.uint8), imgId, gt)
        segmentation = gt.get("segmentation")
        if isinstance(segmentation, list) and segmentation:
            return maskUtils.merge(maskUtils.frPyObjects(segmentation, im_h, im_w))
        if isinstance(segmentation, dict):
            if isinstance(segmentation["counts"], list):
                return maskUtils.frPyObjects(segmentation, im_h, im_w)
            return segmentation
        return self._rle_on_image(None, imgId, gt)

    def computeDPIoU(self, imgId, catId):
        """Mask IoU [D, G] of the detections' DensePose masks and the ground truth masks."""
        gt, dt = self._anns(imgId, catId)
        if len(gt) == 0 and len(dt) == 0:
            return []
        gtmasks = [self._gt_rle(imgId, g) for g in gt]
        dtmasks = [
            self._rle_on_image(_fortran_uint8(self._extract_mask(d) > 0), imgId, d)
            for d in self._best_dets(dt)
        ]
        iscrowd = [int(g.get("iscrowd", 0)) for g in gt]
        return maskUtils.iou(dtmasks, gtmasks, iscrowd)

    def computeIoU(self, imgId, catId):
        p = self.params
        gt, dt = self._anns(imgId, catId)
        if len(gt) == 0 and len(dt) == 0:
            return []
        dt = self._best_dets(dt)
        if p.iouType == "segm":
            g = [g["segmentation"] for g in gt if g["segmentation"] is not None]
            d = [d["segmentation"] for d in dt if d["segmentation"] is not None]
        elif p.iouType == "bbox":
            g = [g["bbox"] for g in gt]
            d = [d["bbox"] for d in dt]
        else:
            raise Exception("unknown iouType for iou computation")
        iscrowd = [int(o.get("iscrowd", 0)) for o in gt]
        return maskUtils.iou(d, g, iscrowd)

    def computeOks(self, imgId, catId):
        gts = self._gts[imgId, catId]
        dts = self._best_dets(self._dts[imgId, catId])
        if len(gts) == 0 or len(dts) == 0:
            return []
        ious = np.zeros((len(dts), len(gts)))
        variances = (_KEYPOINT_SIGMAS * 2) ** 2
        for j, gt in enumerate(gts):
            xg, yg, vg = (np.array(gt["keypoints"])[offset::3] for offset in range(3))
            visible = vg > 0
            # without visible keypoints, distances are taken to the gt box doubled in size
            x, y, w, h = gt["bbox"]
            x0, x1, y0, y1 = x - w, x + w * 2, y - h, y + h * 2
            for i, dt in enumerate(dts):
                xd, yd = (np.array(dt["keypoints"])[offset::3] for offset in range(2))
                if visible.any():
                    dx = xd - xg
                    dy = yd - yg
                else:
                    dx = np.maximum(0, x0 - xd) + np.maximum(0, xd - x1)
                    dy = np.maximum(0, y0 - yd) + np.maximum(0, yd - y1)
                e = (dx**2 + dy**2) / variances / (gt["area"] + np.spacing(1)) / 2
                if visible.any():
                    e = e[visible]
                ious[i, j] = np.sum(np.exp(-e)) / e.shape[0]
        return ious

    def _extract_mask(self, dt: Dict[str, Any]) -> np.ndarray:
        """Box sized array which is positive at the foreground pixels of a detection."""
        if "densepose" in dt:
            return dt["densepose"].labels_uv_uint8[0].numpy()
        if "cse_mask" in dt:
            return dt["cse_mask"]
        if "coarse_segm" in dt:
            coarse_segm = dt["coarse_segm"]
        elif "record_id" in dt:
            assert (
                self.multi_storage is not None
            ), f"Storage record id encountered in a detection {dt}, but no storage provided!"
            coarse_segm = self.multi_storage.get(dt["rank"], dt["record_id"])["coarse_segm"]
        else:
            raise Exception(f"No mask data in the detection: {dt}")
        labels = resample_coarse_segm_tensor_to_bbox(coarse_segm.unsqueeze(0), dt["bbox"])
        return labels[0].numpy().astype(np.uint8)

    def _extract_iuv(self, densepose_data: np.ndarray, py: np.ndarray, px: np.ndarray, gt):
        """
        I, U and V at the points (py, px) of quantized results [3, H, W] of
        uint8, or what the data mode puts in their place.
        """
        mode = self._dpDataMode
        if mode not in tuple(DensePoseDataMode):
            raise ValueError(f"Unknown data mode: {mode}")
        if mode in (DensePoseDataMode.IUV_DT, DensePoseDataMode.I_DT_UV_0):
            ipoints = densepose_data[0, py, px]
        else:
            ipoints = np.array(gt["dp_I"])
        if mode in (DensePoseDataMode.IUV_DT, DensePoseDataMode.I_GT_UV_DT):
            upoints = densepose_data[1, py, px] / 255.0
            vpoints = densepose_data[2, py, px] / 255.0
        elif mode == DensePoseDataMode.IUV_GT:
            upoints = np.array(gt["dp_U"])
            vpoints = np.array(gt["dp_V"])
        else:
            upoints = np.zeros(len(ipoints))
            vpoints = np.zeros(len(ipoints))
        return ipoints, upoints, vpoints

    def computeOgps_single_pair(self, dt, gt, py, px, pt_mask):
        """
        Geodesic distances between the annotated points of `gt` and what `dt`
        estimates at their pixels (py, px), with the normalizing distances.
        pt_mask is -1 for the points outside the detection box.
        """
        data = dt
        if "densepose" not in dt and "u" not in dt and "record_id" in dt:
            assert (
                self.multi_storage is not None
            ), f"Storage record id encountered in detection {dt}, but no storage provided!"
            data = self.multi_storage.get(dt["rank"], dt["record_id"])
            data["bbox"] = dt["bbox"]
            if "u" not in data and "embedding" not in data:
                raise Exception(f"Unknown record format: {data}")
        if "densepose" in data:
            labels_uv_uint8 = data["densepose"].labels_uv_uint8
        elif "u" in data:
            labels = resample_fine_and_coarse_segm_tensors_to_bbox(
                data["fine_segm"].unsqueeze(0), data["coarse_segm"].unsqueeze(0), data["bbox"]
            )
            uv = resample_uv_tensors_to_bbox(
                data["u"].unsqueeze(0), data["v"].unsqueeze(0), labels.squeeze(0), data["bbox"]
            )
            labels_uv_uint8 = torch.cat((labels.byte(), (uv * 255).clamp(0, 255).byte()))
        elif "embedding" in data:
            return self.computeOgps_single_pair_cse(
                gt, py, px, pt_mask, data["coarse_segm"], data["embedding"], data["bbox"]
            )
        else:
            raise Exception(f"Unknown detection format: {dt}")
        ipoints, upoints, vpoints = self._extract_iuv(labels_uv_uint8.numpy(), py, px, gt)
        ipoints[pt_mask == -1] = 0
        return self.computeOgps_single_pair_iuv(gt, ipoints, upoints, vpoints)

    def computeOgps_single_pair_iuv(self, gt, ipoints, upoints, vpoints):
        verts_gt, verts_gt_smpl = self.findAllClosestVerts(
            np.array(gt["dp_I"]), np.array(gt["dp_U"]), np.array(gt["dp_V"])
        )
        _, verts_dt_smpl = self.findAllClosestVerts(ipoints, upoints, vpoints)
        dist = self.getDistancesUV(verts_gt_smpl, verts_dt_smpl)
        mean_distances = self.Mean_Distances[
            self.CoarseParts[self.Part_ids[verts_gt[verts_gt > 0].astype(int) - 1]]
        ]
        return dist, mean_distances

    def computeOgps_single_pair_cse(
        self, gt, py, px, pt_mask, coarse_segm, embedding, bbox_xywh_abs
    ):
        mesh_name = gt["ref_model"]
        # 0-based mesh vertex indices; -1 where the detection has no vertex
        verts_gt = torch.as_tensor(gt["dp_vertex"], dtype=torch.int64)
        labels = resample_coarse_segm_tensor_to_bbox(coarse_segm.unsqueeze(0), bbox_xywh_abs)[0]
        _, _, w, h = bbox_xywh_abs
        embedding = F.interpolate(
            embedding.unsqueeze(0), (int(h), int(w)), mode="bilinear", align_corners=False
        ).squeeze(0)
        inside = pt_mask > -1
        verts_dt = torch.ones_like(verts_gt) * -1
        verts_dt[inside] = self.findClosestVertsCse(
            embedding, torch.from_numpy(py[inside]), torch.from_numpy(px[inside]), labels, mesh_name
        )
        dist = self.getDistancesCse(verts_gt, verts_dt, mesh_name)
        if mesh_name == "smpl_27554" and "dp_I" in gt:
            return dist, self.Mean_Distances[self.CoarseParts[np.array(gt["dp_I"], dtype=int)]]
        return dist, 0.255

    def computeOgps(self, imgId, catId):
        """Returns GPS [D, G] and box IoU [D, G] of detections and ground truths, or []."""
        g = self._gts[imgId, catId]
        d = self._best_dets(self._dts[imgId, catId])
        if len(g) == 0 or len(d) == 0:
            return []
        ious = np.zeros((len(d), len(g)))
        for j, gt in enumerate(g):
            if gt["ignore"]:
                continue
            gx, gy, gw, gh = gt["bbox"]
            # annotated points are given in a 256 x 256 frame of the gt box
            x_img = np.array(gt["dp_x"]) * gw / 255.0 + gx
            y_img = np.array(gt["dp_y"]) * gh / 255.0 + gy
            for i, dt in enumerate(d):
                bbox = dt["bbox"]
                px = (x_img - bbox[0]).astype(int)
                py = (y_img - bbox[1]).astype(int)
                outside = (px >= int(bbox[2])) | (py >= int(bbox[3])) | (px < 0) | (py < 0)
                if outside.all():
                    continue
                px[outside] = 0
                py[outside] = 0
                dists, dist_norms = self.computeOgps_single_pair(dt, gt, py, px, -1.0 * outside)
                ogps_values = np.exp(-(dists**2) / (2 * (dist_norms**2)))
                if len(ogps_values) > 0:
                    ious[i, j] = np.mean(ogps_values)

        iscrowd = [int(o.get("iscrowd", 0)) for o in g]
        ious_bb = maskUtils.iou([dt["bbox"] for dt in d], [gt["bbox"] for gt in g], iscrowd)
        return ious, ious_bb

    def evaluateImg(self, imgId, catId, aRng, maxDet):
        """Matches the detections of one image and category to its ground truths."""
        p = self.params
        densepose = p.iouType == "densepose"
        gt, dt = self._anns(imgId, catId)
        if len(gt) == 0 and len(dt) == 0:
            return None

        for g in gt:
            g["_ignore"] = bool(g["ignore"] or g["area"] < aRng[0] or g["area"] > aRng[1])

        # ignored gt go last, detections are taken by descending score
        gtind = np.argsort([g["_ignore"] for g in gt], kind="mergesort")
        gt = [gt[i] for i in gtind]
        dtind = np.argsort([-d["score"] for d in dt], kind="mergesort")
        dt = [dt[i] for i in dtind[0:maxDet]]
        iscrowd = [int(o.get("iscrowd", 0)) for o in gt]

        ious = self.ious[imgId, catId]
        ioubs = ious
        if len(ious) > 0:
            if densepose:
                ious, ioubs = (iou[:, gtind] for iou in ious)
                if self._dpEvalMode in (DensePoseEvalMode.GPSM, DensePoseEvalMode.IOU):
                    iousM = self.real_ious[imgId, catId][:, gtind]
                    if self._dpEvalMode == DensePoseEvalMode.IOU:
                        ious = iousM
                    else:
                        ious = np.sqrt(iousM * ious)
            else:
                ious = ious[:, gtind]

        T = len(p.iouThrs)
        G = len(gt)
        D = len(dt)
        gtm = np.zeros((T, G))
        dtm = np.zeros((T, D))
        gtIg = np.array([g["_ignore"] for g in gt])
        dtIg = np.zeros((T, D))
        if np.all(gtIg) and densepose:
            dtIg = np.logical_or(dtIg, True)

        if len(ious) > 0:
            for tind, t in enumerate(p.iouThrs):
                for dind, d in enumerate(dt):
                    iou = min([t, 1 - 1e-10])
                    m = -1
                    for gind in range(G):
                        # a matched gt can only be matched again when it is a crowd
                        if gtm[tind, gind] > 0 and not iscrowd[gind]:
                            continue
                        # a match to a regular gt is not given up for an ignored gt
                        if m > -1 and gtIg[m] == 0 and gtIg[gind] == 1:
                            break
                        new_iou = ious[dind, gind]
                        if new_iou < iou or new_iou == 0.0:
                            continue
                        iou = new_iou
                        m = gind
                    if m == -1:
                        continue
                    dtIg[tind, dind] = gtIg[m]
                    dtm[tind, dind] = gt[m]["id"]
                    gtm[tind, m] = d["id"]

        if densepose and len(ioubs) > 0:
            # Detections left unmatched at the highest threshold are matched by box
            # IoU >= 0.8 and take over the ignore flag of that gt at all thresholds.
            tind = T - 1
            for dind, d in enumerate(dt):
                if dtm[tind, dind] != 0:
                    continue
                ioub = 0.8
                m = -1
                for gind in range(G):
                    if gtm[tind, gind] > 0 and not iscrowd[gind]:
                        continue
                    if ioubs[dind, gind] < ioub:
                        continue
                    ioub = ioubs[dind, gind]
                    m = gind
                if m > -1:
                    dtIg[:, dind] = gtIg[m]
                    if gtIg[m]:
                        dtm[tind, dind] = gt[m]["id"]
                        gtm[tind, m] = d["id"]

        # unmatched detections outside of the area range are ignored
        out_of_range = np.array([d["area"] < aRng[0] or d["area"] > aRng[1] for d in dt])
        dtIg = np.logical_or(dtIg, np.logical_and(dtm == 0, out_of_range.reshape((1, D))))
        return {
            "image_id": imgId,
            "category_id": catId,
            "aRng": aRng,
            "maxDet": maxDet,
            "dtIds": [d["id"] for d in dt],
            "gtIds": [g["id"] for g in gt],
            "dtMatches": dtm,
            "gtMatches": gtm,
            "dtScores": [d["score"] for d in dt],
            "gtIgnore": gtIg,
            "dtIgnore": dtIg,
        }

    def accumulate(self, p=None):
        """
        Fills `eval` with "precision" [T, R, K, A, M] and "recall" [T, K, A, M]
        for IoU thresholds, recall thresholds, categories, area ranges and max
        detections; -1 where there is no ground truth.
        """
        logger.info("Accumulating evaluation results...")
        tic = time.time()
        if not self.evalImgs:
            logger.info("Please run evaluate() first")
        if p is None:
            p = self.params
        p.catIds = p.catIds if p.useCats == 1 else [-1]
        T = len(p.iouThrs)
        R = len(p.recThrs)
        K = len(p.catIds) if p.useCats else 1
        A = len(p.areaRng)
        M = len(p.maxDets)
        precision = -(np.ones((T, R, K, A, M)))
        recall = -(np.ones((T, K, A, M)))

        logger.info("Categories: {}".format(p.catIds))
        # only the settings that evaluate() ran with are accumulated
        _pe = self._paramsEval
        setK = set(_pe.catIds if _pe.useCats else [-1])
        setA = set(map(tuple, _pe.areaRng))
        setM = set(_pe.maxDets)
        setI = set(_pe.imgIds)
        k_list = [n for n, k in enumerate(p.catIds) if k in setK]
        m_list = [m for m in p.maxDets if m in setM]
        a_list = [n for n, a in enumerate(p.areaRng) if tuple(a) in setA]
        i_list = [n for n, i in enumerate(p.imgIds) if i in setI]
        I0 = len(_pe.imgIds)
        A0 = len(_pe.areaRng)
        for k, k0 in enumerate(k_list):
            for a, a0 in enumerate(a_list):
                first = (k0 * A0 + a0) * I0
                E = [self.evalImgs[first + i] for i in i_list]
                E = [e for e in E if e is not None]
                if len(E) == 0:
                    continue
                gtIg = np.concatenate([e["gtIgnore"] for e in E])
                npig = np.count_nonzero(gtIg == 0)
                if npig == 0:
                    continue
                for m, maxDet in enumerate(m_list):
                    dtScores = np.concatenate([e["dtScores"][0:maxDet] for e in E])
                    # mergesort, to be consistent with the Matlab implementation
                    order = np.argsort(-dtScores, kind="mergesort")
                    dtm = np.concatenate([e["dtMatches"][:, 0:maxDet] for e in E], axis=1)[:, order]
                    dtIg = np.concatenate([e["dtIgnore"][:, 0:maxDet] for e in E], axis=1)[:, order]
                    counted = np.logical_not(dtIg)
                    tp_sum = np.cumsum(np.logical_and(dtm, counted), axis=1).astype(dtype=float)
                    fp_sum = np.cumsum(
                        np.logical_and(np.logical_not(dtm), counted), axis=1
                    ).astype(dtype=float)
                    nd = tp_sum.shape[1]
                    for t, (tp, fp) in enumerate(zip(tp_sum, fp_sum)):
                        rc = tp / npig
                        pr = tp / (fp + tp + np.spacing(1))
                        recall[t, k, a, m] = rc[-1] if nd else 0
                        # each precision is raised to the highest one at a higher recall
                        pr = np.maximum.accumulate(pr[::-1])[::-1]
                        inds = np.searchsorted(rc, p.recThrs, side="left")
                        reached = inds < nd
                        q = np.zeros((R,))
                        q[reached] = pr[inds[reached]]
                        precision[t, :, k, a, m] = q
        logger.info(
            "Final: max precision {}, min precision {}".format(np.max(precision), np.min(precision))
        )
        self.eval = {
            "params": p,
            "counts": [T, R, K, A, M],
            "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "precision": precision,
            "recall": recall,
        }
        logger.info("DONE (t={:0.2f}s).".format(time.time() - tic))

    def summarize(self):
        """Logs the summary metrics and stores them in `stats`."""
        if not self.eval:
            raise Exception("Please run accumulate() first")
        p = self.params
        measure = {"keypoints": "OKS", "densepose": "OGPS"}.get(p.iouType, "IoU")

        def _summarize(ap=1, iouThr=None, areaRng="all", maxDets=100):
            iStr = " {:<18} {} @[ {}={:<9} | area={:>6s} | maxDets={:>3d} ] = {:0.3f}"
            titleStr = "Average Precision" if ap == 1 else "Average Recall"
            typeStr = "(AP)" if ap == 1 else "(AR)"
            iouStr = (
                "{:0.2f}:{:0.2f}".format(p.iouThrs[0], p.iouThrs[-1])
                if iouThr is None
                else "{:0.2f}".format(iouThr)
            )
            aind = [i for i, aRng in enumerate(p.areaRngLbl) if aRng == areaRng]
            mind = [i for i, mDet in enumerate(p.maxDets) if mDet == maxDets]
            s = self.eval["precision" if ap == 1 else "recall"]
            if iouThr is not None:
                s = s[np.where(np.abs(iouThr - p.iouThrs) < 0.001)[0]]
            s = s[..., aind, mind]
            mean_s = -1 if len(s[s > -1]) == 0 else np.mean(s[s > -1])
            logger.info(iStr.format(titleStr, typeStr, measure, iouStr, areaRng, maxDets, mean_s))
            return mean_s

        # (ap, iouThr, areaRng, maxDets) of each entry of stats
        if p.iouType in ["segm", "bbox"]:
            most = p.maxDets[2]
            areas = ["small", "medium", "large"]
            specs = (
                [(1, None, "all", 100), (1, 0.5, "all", most), (1, 0.75, "all", most)]
                + [(1, None, area, most) for area in areas]
                + [(0, None, "all", maxDets) for maxDets in p.maxDets[:3]]
                + [(0, None, area, most) for area in areas]
            )
        else:
            most = 20 if p.iouType == "keypoints" else p.maxDets[0]
            thresholds = [0.5, 0.75]
            if p.iouType == "densepose":
                min_threshold = p.iouThrs.min()
                thresholds = [
                    thr
                    for thr, limit in ((0.2, 0.201), (0.3, 0.301), (0.4, 0.401))
                    if min_threshold <= limit
                ] + thresholds

            def specs_for(ap, thresholds):
                return (
                    [(ap, None, "all", most)]
                    + [(ap, thr, "all", most) for thr in thresholds]
                    + [(ap, None, area, most) for area in ("medium", "large")]
                )

            specs = specs_for(1, thresholds) + specs_for(0, [0.5, 0.75])
        self.stats = np.array([_summarize(*spec) for spec in specs], dtype=float)

    def __str__(self):
        self.summarize()

    def findAllClosestVerts(self, i_points, u_points, v_points):
        """
        For points given by part label and UV, returns the 1-based ids of the
        closest vertices of the subdivided mesh (-1 without a part) and of the
        SMPL mesh (0 without a part).
        """
        closest = np.ones(i_points.shape) * -1
        for part in range(1, 25):
            selected = i_points == part
            if selected.any():
                uvs = np.array([u_points[selected], v_points[selected]])
                distances = ssd.cdist(self.Part_UVs[part - 1].transpose(), uvs.transpose())
                nearest = np.argmin(distances, axis=0)
                closest[selected] = self.Part_ClosestVertInds[part - 1][nearest]
        closest_smpl = self.PDIST_transform[closest.astype(int) - 1]
        closest_smpl[closest < 0] = 0
        return closest, closest_smpl

    def findClosestVertsCse(self, embedding, py, px, mask, mesh_name):
        mesh_vertex_embeddings = self.embedder(mesh_name)
        pixel_embeddings = embedding[:, py, px].t().to(device="cuda")
        edm = squared_euclidean_distance_matrix(pixel_embeddings, mesh_vertex_embeddings)
        vertex_indices = edm.argmin(dim=1).cpu()
        vertex_indices[mask[py, px] <= 0] = -1
        return vertex_indices

    def getDistancesCse(self, cVertsGT, cVerts, mesh_name):
        geodists_vertices = torch.ones_like(cVertsGT) * float("inf")
        selected = (cVertsGT >= 0) * (cVerts >= 0)
        mesh = create_mesh(mesh_name, "cpu")
        geodists_vertices[selected] = mesh.geodists[cVertsGT[selected], cVerts[selected]]
        return geodists_vertices.numpy()

    def getDistancesUV(self, cVertsGT, cVerts):
        """
        Geodesic distances of pairs of 1-based SMPL vertices, for the pairs
        with a ground truth vertex; inf where the estimate has none.
        """
        dists = []
        for vert_gt, vert in zip(cVertsGT, cVerts):
            if vert_gt > 0:
                if vert <= 0:
                    dists.append(np.inf)
                elif vert == vert_gt:
                    dists.append(0)
                else:
                    low, high = sorted((int(vert_gt) - 1, int(vert) - 1))
                    dists.append(self.Pdist_matrix[high * (high - 1) // 2 + low][0])
        return np.atleast_1d(np.array(dists).squeeze())
