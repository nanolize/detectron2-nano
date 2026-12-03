from detectron2.data.catalog import MetadataCatalog
from detectron2.utils.file_io import PathManager

from ..structures.transform_data import DensePoseTransformData


def load_for_dataset(dataset_name):
    path = MetadataCatalog.get(dataset_name).densepose_transform_src
    return DensePoseTransformData.load(PathManager.get_local_path(path))


def load_from_cfg(cfg):
    return load_for_dataset(cfg.DATASETS.TEST[0])
