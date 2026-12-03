import copy
import logging
import numpy as np
import time
from pycocotools.cocoeval import COCOeval

from detectron2 import _C

logger = logging.getLogger(__name__)


class COCOeval_opt(COCOeval):
    """COCOeval whose per-image evaluation and accumulation run in C++."""

    def evaluate(self):
        """
        Fills self._evalImgs_cpp, which only accumulate() can read; self.evalImgs is not
        filled, unlike in COCOeval.
        """
        tic = time.time()

        p = self.params
        if p.useSegm is not None:
            p.iouType = "segm" if p.useSegm == 1 else "bbox"
        logger.info("Evaluate annotation type *{}*".format(p.iouType))
        p.imgIds = list(np.unique(p.imgIds))
        if p.useCats:
            p.catIds = list(np.unique(p.catIds))
        p.maxDets = sorted(p.maxDets)

        self._prepare()

        catIds = p.catIds if p.useCats else [-1]
        if p.iouType in ("segm", "bbox"):
            computeIoU = self.computeIoU
        elif p.iouType == "keypoints":
            computeIoU = self.computeOks
        self.ious = {
            (imgId, catId): computeIoU(imgId, catId) for imgId in p.imgIds for catId in catIds
        }

        def to_cpp(instances_by_key, is_det):
            # [image][category][instance]; one category of everything without useCats
            per_image = [
                [
                    [
                        _C.InstanceAnnotation(
                            int(o["id"]),
                            o["score"] if is_det else o.get("score", 0.0),
                            o["area"],
                            bool(o.get("iscrowd", 0)),
                            bool(o.get("ignore", 0)),
                        )
                        for o in instances_by_key[imgId, catId]
                    ]
                    for catId in p.catIds
                ]
                for imgId in p.imgIds
            ]
            if not p.useCats:
                per_image = [[[o for c in i for o in c]] for i in per_image]
            return per_image

        ious = [[self.ious[imgId, catId] for catId in catIds] for imgId in p.imgIds]
        self._evalImgs_cpp = _C.COCOevalEvaluateImages(
            p.areaRng, p.maxDets[-1], p.iouThrs, ious, to_cpp(self._gts, False), to_cpp(self._dts, True)
        )
        self._evalImgs = None

        self._paramsEval = copy.deepcopy(self.params)
        logger.info(
            "COCOeval_opt.evaluate() finished in {:0.2f} seconds.".format(time.time() - tic)
        )

    def accumulate(self):
        logger.info("Accumulating evaluation results...")
        tic = time.time()
        assert hasattr(
            self, "_evalImgs_cpp"
        ), "evaluate() must be called before accmulate() is called."

        self.eval = _C.COCOevalAccumulate(self._paramsEval, self._evalImgs_cpp)

        # counts: [T, R, K, A, M]; recall has no R
        counts = self.eval["counts"]
        self.eval["recall"] = np.array(self.eval["recall"]).reshape(counts[:1] + counts[2:])
        self.eval["precision"] = np.array(self.eval["precision"]).reshape(counts)
        self.eval["scores"] = np.array(self.eval["scores"]).reshape(counts)
        logger.info(
            "COCOeval_opt.accumulate() finished in {:0.2f} seconds.".format(time.time() - tic)
        )
