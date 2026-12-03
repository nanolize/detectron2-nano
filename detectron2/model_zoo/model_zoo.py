import os
from typing import Optional
import torch

from detectron2.checkpoint.detection_checkpoint import DetectionCheckpointer
from detectron2.config.config import CfgNode, get_cfg
from detectron2.config.instantiate import instantiate
from detectron2.config.lazy import LazyConfig
from detectron2.modeling.meta_arch.build import build_model

# The released models, by config directory and config name without extension. A value
# "<run id>/<hash>" stands for the file "<run id>/model_final_<hash>.pkl".
_RELEASED_MODELS = {
    "COCO-Detection": {
        "faster_rcnn_R_50_C4_1x": "137257644/721ade",
        "faster_rcnn_R_50_DC5_1x": "137847829/51d356",
        "faster_rcnn_R_50_FPN_1x": "137257794/b275ba",
        "faster_rcnn_R_50_C4_3x": "137849393/f97cb7",
        "faster_rcnn_R_50_DC5_3x": "137849425/68d202",
        "faster_rcnn_R_50_FPN_3x": "137849458/280758",
        "faster_rcnn_R_101_C4_3x": "138204752/298dad",
        "faster_rcnn_R_101_DC5_3x": "138204841/3e0943",
        "faster_rcnn_R_101_FPN_3x": "137851257/f6e8b1",
        "faster_rcnn_X_101_32x8d_FPN_3x": "139173657/68b088",
        "retinanet_R_50_FPN_1x": "190397773/bfca0b",
        "retinanet_R_50_FPN_3x": "190397829/5bd44e",
        "retinanet_R_101_FPN_3x": "190397697/971ab9",
        "rpn_R_50_C4_1x": "137258005/450694",
        "rpn_R_50_FPN_1x": "137258492/02ce48",
        "fast_rcnn_R_50_FPN_1x": "137635226/e5f7ce",
    },
    "COCO-InstanceSegmentation": {
        "mask_rcnn_R_50_C4_1x": "137259246/9243eb",
        "mask_rcnn_R_50_DC5_1x": "137260150/4f86c3",
        "mask_rcnn_R_50_FPN_1x": "137260431/a54504",
        "mask_rcnn_R_50_C4_3x": "137849525/4ce675",
        "mask_rcnn_R_50_DC5_3x": "137849551/84107b",
        "mask_rcnn_R_50_FPN_3x": "137849600/f10217",
        "mask_rcnn_R_101_C4_3x": "138363239/a2914c",
        "mask_rcnn_R_101_DC5_3x": "138363294/0464b7",
        "mask_rcnn_R_101_FPN_3x": "138205316/a3ec72",
        "mask_rcnn_X_101_32x8d_FPN_3x": "139653917/2d9806",
    },
    "new_baselines": {
        "mask_rcnn_R_50_FPN_100ep_LSJ": "42047764/bb69de",
        "mask_rcnn_R_50_FPN_200ep_LSJ": "42047638/89a8d3",
        "mask_rcnn_R_50_FPN_400ep_LSJ": "42019571/14d201",
        "mask_rcnn_R_101_FPN_100ep_LSJ": "42025812/4f7b58",
        "mask_rcnn_R_101_FPN_200ep_LSJ": "42131867/0bb7ae",
        "mask_rcnn_R_101_FPN_400ep_LSJ": "42073830/f96b26",
        "mask_rcnn_regnetx_4gf_dds_FPN_100ep_LSJ": "42047771/b7fbab",
        "mask_rcnn_regnetx_4gf_dds_FPN_200ep_LSJ": "42132721/5d87c1",
        "mask_rcnn_regnetx_4gf_dds_FPN_400ep_LSJ": "42025447/f1362d",
        "mask_rcnn_regnety_4gf_dds_FPN_100ep_LSJ": "42047784/6ba57e",
        "mask_rcnn_regnety_4gf_dds_FPN_200ep_LSJ": "42047642/27b9c1",
        "mask_rcnn_regnety_4gf_dds_FPN_400ep_LSJ": "42045954/ef3a80",
    },
    "COCO-Keypoints": {
        "keypoint_rcnn_R_50_FPN_1x": "137261548/04e291",
        "keypoint_rcnn_R_50_FPN_3x": "137849621/a6e10b",
        "keypoint_rcnn_R_101_FPN_3x": "138363331/997cc7",
        "keypoint_rcnn_X_101_32x8d_FPN_3x": "139686956/5ad38f",
    },
    "COCO-PanopticSegmentation": {
        "panoptic_fpn_R_50_1x": "139514544/dbfeb4",
        "panoptic_fpn_R_50_3x": "139514569/c10459",
        "panoptic_fpn_R_101_3x": "139514519/cafdb1",
    },
    "LVISv0.5-InstanceSegmentation": {
        "mask_rcnn_R_50_FPN_1x": "144219072/571f7c",
        "mask_rcnn_R_101_FPN_1x": "144219035/824ab5",
        "mask_rcnn_X_101_32x8d_FPN_1x": "144219108/5e3439",
    },
    "Cityscapes": {
        "mask_rcnn_R_50_FPN": "142423278/af9cf5",
    },
    "PascalVOC-Detection": {
        "faster_rcnn_R_50_C4": "142202221/b1acc2",
    },
    "Misc": {
        "mask_rcnn_R_50_FPN_1x_dconv_c3-c5": "138602867/65c703",
        "mask_rcnn_R_50_FPN_3x_dconv_c3-c5": "144998336/821d0b",
        "cascade_mask_rcnn_R_50_FPN_1x": "138602847/e9d89b",
        "cascade_mask_rcnn_R_50_FPN_3x": "144998488/480dd8",
        "mask_rcnn_R_50_FPN_3x_syncbn": "169527823/3b3c51",
        "mask_rcnn_R_50_FPN_3x_gn": "138602888/dc5d9e",
        "scratch_mask_rcnn_R_50_FPN_3x_gn": "138602908/01ca85",
        "scratch_mask_rcnn_R_50_FPN_9x_gn": "183808979/da7b4c",
        "scratch_mask_rcnn_R_50_FPN_9x_syncbn": "184226666/5ce33e",
        "panoptic_fpn_R_101_dconv_cascade_gn_3x": "139797668/be35db",
        "cascade_mask_rcnn_X_152_32x8d_FPN_IN5k_gn_dconv": "18131413/model_0039999_e76410.pkl",
    },
    "Detectron1-Comparisons": {
        "faster_rcnn_R_50_FPN_noaug_1x": "137781054/7ab50c",
        "mask_rcnn_R_50_FPN_noaug_1x": "137781281/62ca52",
        "keypoint_rcnn_R_50_FPN_1x": "137781195/cce136",
    },
}


class _ModelZooUrls:
    S3_PREFIX = "https://dl.fbaipublicfiles.com/detectron2/"

    # config path without extension -> path of the model file below S3_PREFIX + config path
    CONFIG_PATH_TO_URL_SUFFIX = {
        f"{directory}/{name}": (
            model if model.endswith(".pkl") else "{}/model_final_{}.pkl".format(*model.split("/"))
        )
        for directory, models in _RELEASED_MODELS.items()
        for name, model in models.items()
    }

    @staticmethod
    def query(config_path: str) -> Optional[str]:
        name = config_path.replace(".yaml", "").replace(".py", "")
        suffix = _ModelZooUrls.CONFIG_PATH_TO_URL_SUFFIX.get(name)
        if suffix is None:
            return None
        return _ModelZooUrls.S3_PREFIX + name + "/" + suffix


def get_checkpoint_url(config_path):
    url = _ModelZooUrls.query(config_path)
    if url is None:
        raise RuntimeError("Pretrained model for {} is not available!".format(config_path))
    return url


def get_config_file(config_path):
    cfg_file = os.path.join(os.path.dirname(__file__), "configs", config_path)
    if not os.path.exists(cfg_file):
        raise RuntimeError("{} not available in Model Zoo!".format(config_path))
    return cfg_file


def get_config(config_path, trained: bool = False):
    """trained: point the config's initial weights to the model released for it."""
    cfg_file = get_config_file(config_path)
    if cfg_file.endswith(".yaml"):
        cfg = get_cfg()
        cfg.merge_from_file(cfg_file)
        if trained:
            cfg.MODEL.WEIGHTS = get_checkpoint_url(config_path)
        return cfg
    elif cfg_file.endswith(".py"):
        cfg = LazyConfig.load(cfg_file)
        if trained:
            url = get_checkpoint_url(config_path)
            if "train" not in cfg or "init_checkpoint" not in cfg.train:
                raise NotImplementedError
            cfg.train.init_checkpoint = url
        return cfg


def get(config_path, trained: bool = False, device: Optional[str] = None):
    """device: defaults to the config's, or to "cpu" without CUDA. The model is in training mode."""
    cfg = get_config(config_path, trained)
    if device is None and not torch.cuda.is_available():
        device = "cpu"

    if isinstance(cfg, CfgNode):
        if device is not None:
            cfg.MODEL.DEVICE = device
        model = build_model(cfg)
        DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    else:
        model = instantiate(cfg.model)
        if device is not None:
            model = model.to(device)
        if "train" in cfg and "init_checkpoint" in cfg.train:
            DetectionCheckpointer(model).load(cfg.train.init_checkpoint)
    return model
