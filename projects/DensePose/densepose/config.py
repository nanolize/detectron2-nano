from detectron2.config.config import CfgNode as CN


def add_dataset_category_config(cfg: CN) -> None:
    """Category whitelisting and mapping options of datasets, and the class to mesh mapping."""
    cfg.DATASETS.CATEGORY_MAPS = CN(new_allowed=True)
    cfg.DATASETS.WHITELISTED_CATEGORIES = CN(new_allowed=True)
    cfg.DATASETS.CLASS_TO_MESH_NAME_MAPPING = CN(new_allowed=True)


def add_evaluation_config(cfg: CN) -> None:
    cfg.DENSEPOSE_EVALUATION = CN(
        {
            # "iou" or "cse": the kind of data the model produces
            "TYPE": "iou",
            # where results are kept: "none" (with the predictions, memory intensive),
            # "ram" (per process, less memory) or "file" (per process, least memory)
            "STORAGE": "none",
            "MIN_IOU_THRESHOLD": 0.5,
            # non-distributed inference is slower but can avoid running out of RAM
            "DISTRIBUTED_INFERENCE": True,
            # mesh alignment by vertex embeddings (CSE only), and the meshes to compute it for
            "EVALUATE_MESH_ALIGNMENT": False,
            "MESH_ALIGNMENT_MESH_NAMES": [],
        }
    )


def add_bootstrap_config(cfg: CN) -> None:
    cfg.BOOTSTRAP_DATASETS = []
    cfg.BOOTSTRAP_MODEL = CN({"WEIGHTS": "", "DEVICE": "cuda"})


def get_bootstrap_dataset_config() -> CN:
    cfg = CN(
        {
            "DATASET": "",
            "RATIO": 0.1,
            # batch sizes of the model inputs and of the grouped model outputs
            "INFERENCE": {"INPUT_BATCH_SIZE": 4, "OUTPUT_BATCH_SIZE": 2},
        }
    )
    cfg.IMAGE_LOADER = CN(
        {
            "TYPE": "",
            "BATCH_SIZE": 4,
            "NUM_WORKERS": 4,
            "CATEGORIES": [],
            "MAX_COUNT_PER_CATEGORY": 1_000_000,
        },
        new_allowed=True,
    )
    cfg.IMAGE_LOADER.CATEGORY_TO_CLASS_MAPPING = CN(new_allowed=True)
    cfg.DATA_SAMPLER = CN({"TYPE": "", "USE_GROUND_TRUTH_CATEGORIES": False}, new_allowed=True)
    cfg.FILTER = CN({"TYPE": ""}, new_allowed=True)
    return cfg


def load_bootstrap_config(cfg: CN) -> None:
    """Turns the plain dicts of cfg.BOOTSTRAP_DATASETS into CfgNodes with the defaults."""
    if not cfg.BOOTSTRAP_DATASETS:
        return

    nodes = []
    for dataset_cfg in cfg.BOOTSTRAP_DATASETS:
        node = get_bootstrap_dataset_config().clone()
        node.merge_from_other_cfg(CN(dataset_cfg))
        nodes.append(node)
    cfg.BOOTSTRAP_DATASETS = nodes


def add_densepose_head_cse_config(cfg: CN) -> None:
    """Options of Continuous Surface Embeddings (CSE)."""
    cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE = CN(
        {
            "EMBED_SIZE": 16,
            # normalization coefficients of embedding and geodesic distances
            "EMBEDDING_DIST_GAUSS_SIGMA": 0.01,
            "GEODESIC_DIST_GAUSS_SIGMA": 0.01,
            "EMBED_LOSS_WEIGHT": 0.6,
            # "EmbeddingLoss": cross-entropy on vertex labels; "SoftEmbeddingLoss": the same
            # with a Gaussian penalty on the distance between vertices
            "EMBED_LOSS_NAME": "EmbeddingLoss",
            "FEATURES_LR_FACTOR": 1.0,
            "EMBEDDING_LR_FACTOR": 1.0,
            "SHAPE_TO_SHAPE_CYCLE_LOSS": {
                "ENABLED": False,
                "WEIGHT": 0.025,
                "NORM_P": 2,
                "TEMPERATURE": 0.05,
                # size of the random subset of vertices in the loss; all when not positive
                "MAX_NUM_VERTICES": 4936,
            },
            "PIX_TO_SHAPE_CYCLE_LOSS": {
                "ENABLED": False,
                "WEIGHT": 0.0001,
                "NORM_P": 2,
                # map images to all meshes and back, not only to the gt meshes of the batch
                "USE_ALL_MESHES_NOT_GT_ONLY": False,
                # pixels sampled at most from every instance; all when not positive
                "NUM_PIXELS_TO_SAMPLE": 100,
                # normalization of pixel to pixel distances; higher is smoother
                "PIXEL_SIGMA": 5.0,
                "TEMPERATURE_PIXEL_TO_VERTEX": 0.05,
                "TEMPERATURE_VERTEX_TO_PIXEL": 0.05,
            },
        }
    )
    # embedder specifications per mesh
    cfg.MODEL.ROI_DENSEPOSE_HEAD.CSE.EMBEDDERS = CN(new_allowed=True)


def add_densepose_head_config(cfg: CN) -> None:
    cfg.MODEL.DENSEPOSE_ON = True
    cfg.MODEL.ROI_DENSEPOSE_HEAD = CN(
        {
            "NAME": "",
            "NUM_STACKED_CONVS": 8,
            "NUM_PATCHES": 24,
            "DECONV_KERNEL": 4,
            "CONV_HEAD_DIM": 512,
            "CONV_HEAD_KERNEL": 3,
            "UP_SCALE": 2,
            "HEATMAP_SIZE": 112,
            "POOLER_TYPE": "ROIAlignV2",
            "POOLER_RESOLUTION": 28,
            "POOLER_SAMPLING_RATIO": 2,
            "NUM_COARSE_SEGM_CHANNELS": 2,  # 15 or 2
            # an RoI with at least this overlap is foreground
            "FG_IOU_THRESHOLD": 0.7,
            # loss weights of annotation masks (14 parts), surface parts (24) and UV regression
            "INDEX_WEIGHTS": 5.0,
            "PART_WEIGHTS": 1.0,
            "POINT_REGRESSION_WEIGHTS": 0.01,
            "COARSE_SEGM_TRAINED_BY_MASKS": False,
            "DECODER_ON": True,
            "DECODER_NUM_CLASSES": 256,
            "DECODER_CONV_DIMS": 256,
            "DECODER_NORM": "",
            "DECODER_COMMON_STRIDE": 4,
            "DEEPLAB": {"NORM": "GN", "NONLOCAL_ON": 0},
            # a name in DENSEPOSE_PREDICTOR_REGISTRY, e.g. "DensePoseChartPredictor",
            # "DensePoseChartWithConfidencePredictor" (charts with confidences) or
            # "DensePoseEmbeddingWithConfidencePredictor" (CSE)
            "PREDICTOR_NAME": "DensePoseChartWithConfidencePredictor",
            # a name in DENSEPOSE_LOSS_REGISTRY, e.g. "DensePoseChartLoss" or
            # "DensePoseChartWithConfidenceLoss"
            "LOSS_NAME": "DensePoseChartWithConfidenceLoss",
            # learn confidences (variances) of UV and of the segmentation, with a lower bound.
            # TYPE: "iid_iso", independent identically distributed residuals with isotropic
            # covariance, or "indep_aniso", independent residuals with anisotropic covariances
            "UV_CONFIDENCE": {"ENABLED": False, "EPSILON": 0.01, "TYPE": "iid_iso"},
            "SEGM_CONFIDENCE": {"ENABLED": False, "EPSILON": 0.01},
        }
    )
    # rotation angles for training augmentation and for test-time augmentation
    cfg.INPUT.ROTATION_ANGLES = [0]
    cfg.TEST.AUG.ROTATION_ANGLES = ()

    add_densepose_head_cse_config(cfg)


def add_hrnet_config(cfg: CN) -> None:
    """The HRNet backbone; the defaults are HigherHRNet w32."""

    def stage(num_modules, channels):
        return {
            "NUM_MODULES": num_modules,
            "NUM_BRANCHES": len(channels),
            "BLOCK": "BASIC",
            "NUM_BLOCKS": [4] * len(channels),
            "NUM_CHANNELS": channels,
            "FUSE_METHOD": "SUM",
        }

    cfg.MODEL.HRNET = CN(
        {
            "STEM_INPLANES": 64,
            "STAGE2": stage(1, [32, 64]),
            "STAGE3": stage(4, [32, 64, 128]),
            "STAGE4": stage(3, [32, 64, 128, 256]),
            "HRFPN": {"OUT_CHANNELS": 256},
        }
    )


def add_densepose_config(cfg: CN) -> None:
    add_densepose_head_config(cfg)
    add_hrnet_config(cfg)
    add_bootstrap_config(cfg)
    add_dataset_category_config(cfg)
    add_evaluation_config(cfg)
