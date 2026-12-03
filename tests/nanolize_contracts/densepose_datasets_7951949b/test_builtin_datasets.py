"""The built-in DensePose dataset lists and what importing them registers."""

import os
import sys

import pytest

try:
    import densepose  # noqa: F401
except ImportError:  # the DensePose project is not installed: take it from the repository
    REPOSITORY = os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
    )
    sys.path.insert(0, os.path.join(REPOSITORY, "projects", "DensePose"))
    sys.path.append(REPOSITORY)

from densepose.data import maybe_prepend_base_path  # noqa: E402
from densepose.data.datasets.builtin import COCO_DATASETS, LVIS_DATASETS  # noqa: E402
from detectron2.data import DatasetCatalog, MetadataCatalog  # noqa: E402

EXPECTED_COCO = [
    (
        "densepose_coco_2014_train",
        "coco/train2014",
        "coco/annotations/densepose_train2014.json",
    ),
    (
        "densepose_coco_2014_minival",
        "coco/val2014",
        "coco/annotations/densepose_minival2014.json",
    ),
    (
        "densepose_coco_2014_minival_100",
        "coco/val2014",
        "coco/annotations/densepose_minival2014_100.json",
    ),
    (
        "densepose_coco_2014_valminusminival",
        "coco/val2014",
        "coco/annotations/densepose_valminusminival2014.json",
    ),
    (
        "densepose_coco_2014_train_cse",
        "coco/train2014",
        "coco_cse/densepose_train2014_cse.json",
    ),
    (
        "densepose_coco_2014_minival_cse",
        "coco/val2014",
        "coco_cse/densepose_minival2014_cse.json",
    ),
    (
        "densepose_coco_2014_minival_100_cse",
        "coco/val2014",
        "coco_cse/densepose_minival2014_100_cse.json",
    ),
    (
        "densepose_coco_2014_valminusminival_cse",
        "coco/val2014",
        "coco_cse/densepose_valminusminival2014_cse.json",
    ),
    (
        "densepose_chimps",
        "densepose_chimps/images",
        "densepose_chimps/densepose_chimps_densepose.json",
    ),
    (
        "densepose_chimps_cse_train",
        "densepose_chimps/images",
        "densepose_chimps/densepose_chimps_cse_train.json",
    ),
    (
        "densepose_chimps_cse_val",
        "densepose_chimps/images",
        "densepose_chimps/densepose_chimps_cse_val.json",
    ),
    (
        "posetrack2017_train",
        "posetrack2017/posetrack_data_2017",
        "posetrack2017/densepose_posetrack_train2017.json",
    ),
    (
        "posetrack2017_val",
        "posetrack2017/posetrack_data_2017",
        "posetrack2017/densepose_posetrack_val2017.json",
    ),
    ("lvis_v05_train", "coco/train2017", "lvis/lvis_v0.5_plus_dp_train.json"),
    ("lvis_v05_val", "coco/val2017", "lvis/lvis_v0.5_plus_dp_val.json"),
]

EXPECTED_LVIS = [
    ("densepose_lvis_v1_ds1_train_v1", "coco_", "lvis/densepose_lvis_v1_ds1_train_v1.json"),
    ("densepose_lvis_v1_ds1_val_v1", "coco_", "lvis/densepose_lvis_v1_ds1_val_v1.json"),
    ("densepose_lvis_v1_ds2_train_v1", "coco_", "lvis/densepose_lvis_v1_ds2_train_v1.json"),
    ("densepose_lvis_v1_ds2_val_v1", "coco_", "lvis/densepose_lvis_v1_ds2_val_v1.json"),
    (
        "densepose_lvis_v1_ds1_val_animals_100",
        "coco_",
        "lvis/densepose_lvis_v1_val_animals_100_v2.json",
    ),
]

METADATA_URL = "https://dl.fbaipublicfiles.com/densepose/data/"


def as_tuples(datasets):
    return [(d.name, d.images_root, d.annotations_fpath) for d in datasets]


def test_coco_datasets_list():
    assert len(COCO_DATASETS) == 15
    assert as_tuples(COCO_DATASETS) == EXPECTED_COCO
    # the paths are relative to a datasets root that a user prepends
    for dataset in COCO_DATASETS:
        prefixed = maybe_prepend_base_path("/data", dataset.annotations_fpath)
        assert prefixed == "/data/" + dataset.annotations_fpath
        assert maybe_prepend_base_path(None, dataset.images_root) == dataset.images_root


def test_lvis_datasets_list():
    assert len(LVIS_DATASETS) == 5
    assert as_tuples(LVIS_DATASETS) == EXPECTED_LVIS
    for dataset in LVIS_DATASETS:
        prefixed = maybe_prepend_base_path("/data", dataset.annotations_fpath)
        assert prefixed == "/data/" + dataset.annotations_fpath
        assert maybe_prepend_base_path("/data", dataset.images_root) == "/data/coco_"


def test_dataset_names_are_unique_across_both_lists():
    names = [d.name for d in COCO_DATASETS] + [d.name for d in LVIS_DATASETS]
    assert len(names) == 20
    assert len(set(names)) == 20
    assert maybe_prepend_base_path("datasets", names[0]) == "datasets/densepose_coco_2014_train"


@pytest.mark.parametrize("index", range(15))
def test_coco_dataset_is_registered_under_the_default_root(index):
    name, images_root, annotations_fpath = EXPECTED_COCO[index]
    dataset = COCO_DATASETS[index]
    assert name in DatasetCatalog.list()
    metadata = MetadataCatalog.get(name)
    assert metadata.name == name
    assert metadata.json_file == "datasets/" + annotations_fpath
    assert metadata.image_root == "datasets/" + images_root
    assert metadata.json_file == maybe_prepend_base_path("datasets", dataset.annotations_fpath)
    assert metadata.image_root == maybe_prepend_base_path("datasets", dataset.images_root)
    assert metadata.densepose_transform_src == METADATA_URL + "UV_symmetry_transforms.mat"
    assert metadata.densepose_smpl_subdiv == METADATA_URL + "SMPL_subdiv.mat"
    assert metadata.densepose_smpl_subdiv_transform == METADATA_URL + "SMPL_SUBDIV_TRANSFORM.mat"
    assert metadata.densepose_smpl_subdiv == maybe_prepend_base_path(
        METADATA_URL, "SMPL_subdiv.mat"
    )
    # only the LVIS DensePose datasets name an evaluator
    assert metadata.get("evaluator_type", "absent") == "absent"


@pytest.mark.parametrize("index", range(5))
def test_lvis_dataset_is_registered_under_the_default_root(index):
    name, images_root, annotations_fpath = EXPECTED_LVIS[index]
    dataset = LVIS_DATASETS[index]
    assert name in DatasetCatalog.list()
    metadata = MetadataCatalog.get(name)
    assert metadata.name == name
    assert metadata.json_file == "datasets/" + annotations_fpath
    assert metadata.image_root == "datasets/coco_"
    assert images_root == "coco_"
    assert metadata.json_file == maybe_prepend_base_path("datasets", dataset.annotations_fpath)
    assert metadata.image_root == maybe_prepend_base_path("datasets", dataset.images_root)
    assert metadata.evaluator_type == "lvis"
    assert metadata.densepose_transform_src == METADATA_URL + "UV_symmetry_transforms.mat"
    assert metadata.densepose_smpl_subdiv == METADATA_URL + "SMPL_subdiv.mat"
    assert metadata.densepose_smpl_subdiv_transform == METADATA_URL + "SMPL_SUBDIV_TRANSFORM.mat"


@pytest.mark.parametrize(
    "name, images_root, annotations_fpath",
    [
        ("base_coco_2017_train", "coco/train2017", "coco/annotations/instances_train2017.json"),
        ("base_coco_2017_val", "coco/val2017", "coco/annotations/instances_val2017.json"),
        (
            "base_coco_2017_val_100",
            "coco/val2017",
            "coco/annotations/instances_val2017_100.json",
        ),
    ],
)
def test_base_coco_datasets_are_registered_but_not_listed(name, images_root, annotations_fpath):
    assert name in DatasetCatalog.list()
    assert name not in [d.name for d in COCO_DATASETS]
    metadata = MetadataCatalog.get(name)
    assert metadata.json_file == maybe_prepend_base_path("datasets", annotations_fpath)
    assert metadata.json_file == "datasets/" + annotations_fpath
    assert metadata.image_root == "datasets/" + images_root
    assert metadata.densepose_transform_src == METADATA_URL + "UV_symmetry_transforms.mat"


def test_chimpnsee_dataset_is_registered_as_a_video_list():
    assert "chimpnsee" in DatasetCatalog.list()
    metadata = MetadataCatalog.get("chimpnsee")
    assert metadata.video_list_fpath == "datasets/chimpnsee/cdna.eva.mpg.de/video_list.txt"
    assert metadata.video_base_path == "datasets/chimpnsee/cdna.eva.mpg.de"
    assert metadata.video_list_fpath == maybe_prepend_base_path(
        "datasets", "chimpnsee/cdna.eva.mpg.de/video_list.txt"
    )
    assert metadata.category == "chimpanzee"
    assert metadata.dataset_type.value == "video_list"
    # the data set holds no annotations: its loader gives nothing, also when asked again
    assert DatasetCatalog.get("chimpnsee") is None
    assert DatasetCatalog.get("chimpnsee") is None
