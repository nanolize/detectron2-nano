"""
A backward-incompatible change of the config keys needs a new version: increment
_C.VERSION in defaults.py and add a ConverterV{N} here, whose `upgrade` converts a full
(not partial) config in place from N-1 to N and whose `downgrade` does the reverse.
Neither touches VERSION.
"""

import logging
from typing import List, Optional, Tuple

from .config import CfgNode as CN
from .defaults import _C

__all__ = ["upgrade_config", "downgrade_config"]


def _converter(version: int):
    return globals()["ConverterV" + str(version)]


def upgrade_config(cfg: CN, to_version: Optional[int] = None) -> CN:
    """Returns a copy upgraded to `to_version` (default: the latest)."""
    cfg = cfg.clone()
    if to_version is None:
        to_version = _C.VERSION

    assert cfg.VERSION <= to_version, "Cannot upgrade from v{} to v{}!".format(
        cfg.VERSION, to_version
    )
    for k in range(cfg.VERSION + 1, to_version + 1):
        _converter(k).upgrade(cfg)
        cfg.VERSION = k
    return cfg


def downgrade_config(cfg: CN, to_version: int) -> CN:
    """
    Returns a copy downgraded to `to_version`. It only has to recover the defaults of the
    old version, so that an old partial yaml can be merged; it is no general conversion.
    """
    cfg = cfg.clone()
    assert cfg.VERSION >= to_version, "Cannot downgrade from v{} to v{}!".format(
        cfg.VERSION, to_version
    )
    for k in range(cfg.VERSION, to_version, -1):
        _converter(k).downgrade(cfg)
        cfg.VERSION = k - 1
    return cfg


def _lookup(cfg: CN, keys: List[str]):
    for k in keys:
        cfg = cfg[k]
    return cfg


def guess_version(cfg: CN, filename: str) -> int:
    """The version of a partial config without VERSION; the latest when nothing tells."""
    logger = logging.getLogger(__name__)

    def has(name: str) -> bool:
        cur = cfg
        for n in name.split("."):
            if n not in cur:
                return False
            cur = cur[n]
        return True

    if has("MODEL.WEIGHT") or has("TEST.AUG_ON"):
        logger.warning("Config '{}' has no VERSION. Assuming it to be v{}.".format(filename, 1))
        return 1
    logger.warning(
        "Config '{}' has no VERSION. Assuming it to be compatible with latest v{}.".format(
            filename, _C.VERSION
        )
    )
    return _C.VERSION


def _rename(cfg: CN, old: str, new: str) -> None:
    *old_parents, old_key = old.split(".")
    *new_parents, new_key = new.split(".")

    target = cfg
    for k in new_parents:
        target = target.setdefault(k, CN())
    target[new_key] = _lookup(cfg, old_parents)[old_key]

    # Remove the old key, and the nodes that this leaves empty.
    del _lookup(cfg, old_parents)[old_key]
    while old_parents and len(_lookup(cfg, old_parents)) == 0:
        old_key = old_parents.pop()
        del _lookup(cfg, old_parents)[old_key]


class _RenameConverter:
    RENAME: List[Tuple[str, str]] = []  # (old name, new name)

    @classmethod
    def upgrade(cls, cfg: CN) -> None:
        for old, new in cls.RENAME:
            _rename(cfg, old, new)

    @classmethod
    def downgrade(cls, cfg: CN) -> None:
        for old, new in cls.RENAME[::-1]:
            _rename(cfg, new, old)


class ConverterV1(_RenameConverter):
    RENAME = [("MODEL.RPN_HEAD.NAME", "MODEL.RPN.HEAD_NAME")]


class ConverterV2(_RenameConverter):
    RENAME = [
        ("MODEL.WEIGHT", "MODEL.WEIGHTS"),
        ("MODEL.PANOPTIC_FPN.SEMANTIC_LOSS_SCALE", "MODEL.SEM_SEG_HEAD.LOSS_WEIGHT"),
        ("MODEL.PANOPTIC_FPN.RPN_LOSS_SCALE", "MODEL.RPN.LOSS_WEIGHT"),
        ("MODEL.PANOPTIC_FPN.INSTANCE_LOSS_SCALE", "MODEL.PANOPTIC_FPN.INSTANCE_LOSS_WEIGHT"),
        ("MODEL.PANOPTIC_FPN.COMBINE_ON", "MODEL.PANOPTIC_FPN.COMBINE.ENABLED"),
        (
            "MODEL.PANOPTIC_FPN.COMBINE_OVERLAP_THRESHOLD",
            "MODEL.PANOPTIC_FPN.COMBINE.OVERLAP_THRESH",
        ),
        (
            "MODEL.PANOPTIC_FPN.COMBINE_STUFF_AREA_LIMIT",
            "MODEL.PANOPTIC_FPN.COMBINE.STUFF_AREA_LIMIT",
        ),
        (
            "MODEL.PANOPTIC_FPN.COMBINE_INSTANCES_CONFIDENCE_THRESHOLD",
            "MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH",
        ),
        ("MODEL.ROI_HEADS.SCORE_THRESH", "MODEL.ROI_HEADS.SCORE_THRESH_TEST"),
        ("MODEL.ROI_HEADS.NMS", "MODEL.ROI_HEADS.NMS_THRESH_TEST"),
        ("MODEL.RETINANET.INFERENCE_SCORE_THRESHOLD", "MODEL.RETINANET.SCORE_THRESH_TEST"),
        ("MODEL.RETINANET.INFERENCE_TOPK_CANDIDATES", "MODEL.RETINANET.TOPK_CANDIDATES_TEST"),
        ("MODEL.RETINANET.INFERENCE_NMS_THRESHOLD", "MODEL.RETINANET.NMS_THRESH_TEST"),
        ("TEST.DETECTIONS_PER_IMG", "TEST.DETECTIONS_PER_IMAGE"),
        ("TEST.AUG_ON", "TEST.AUG.ENABLED"),
        ("TEST.AUG_MIN_SIZES", "TEST.AUG.MIN_SIZES"),
        ("TEST.AUG_MAX_SIZE", "TEST.AUG.MAX_SIZE"),
        ("TEST.AUG_FLIP", "TEST.AUG.FLIP"),
    ]

    @classmethod
    def upgrade(cls, cfg: CN) -> None:
        super().upgrade(cfg)

        # The anchor keys of the active architecture move to ANCHOR_GENERATOR; the other's go.
        used, unused = "RPN", "RETINANET"
        if cfg.MODEL.META_ARCHITECTURE == "RetinaNet":
            used, unused = unused, used
        for key, new_key in (("ANCHOR_ASPECT_RATIOS", "ASPECT_RATIOS"), ("ANCHOR_SIZES", "SIZES")):
            _rename(cfg, f"MODEL.{used}.{key}", f"MODEL.ANCHOR_GENERATOR.{new_key}")
            del cfg["MODEL"][unused][key]
        del cfg["MODEL"]["RETINANET"]["ANCHOR_STRIDES"]

    @classmethod
    def downgrade(cls, cfg: CN) -> None:
        super().downgrade(cfg)

        _rename(cfg, "MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS", "MODEL.RPN.ANCHOR_ASPECT_RATIOS")
        _rename(cfg, "MODEL.ANCHOR_GENERATOR.SIZES", "MODEL.RPN.ANCHOR_SIZES")
        cfg.MODEL.RETINANET.ANCHOR_ASPECT_RATIOS = cfg.MODEL.RPN.ANCHOR_ASPECT_RATIOS
        cfg.MODEL.RETINANET.ANCHOR_SIZES = cfg.MODEL.RPN.ANCHOR_SIZES
        cfg.MODEL.RETINANET.ANCHOR_STRIDES = []
