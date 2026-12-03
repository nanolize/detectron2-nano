import logging

from detectron2.utils.file_io import PathHandler, PathManager


class ModelCatalog:
    S3_C2_DETECTRON_PREFIX = "https://dl.fbaipublicfiles.com/detectron"

    C2_IMAGENET_MODELS = {
        "MSRA/R-50": "ImageNetPretrained/MSRA/R-50.pkl",
        "MSRA/R-101": "ImageNetPretrained/MSRA/R-101.pkl",
        "FAIR/R-50-GN": "ImageNetPretrained/47261647/R-50-GN.pkl",
        "FAIR/R-101-GN": "ImageNetPretrained/47592356/R-101-GN.pkl",
        "FAIR/X-101-32x8d": "ImageNetPretrained/20171220/X-101-32x8d.pkl",
        "FAIR/X-101-64x4d": "ImageNetPretrained/FBResNeXt/X-101-64x4d.pkl",
        "FAIR/X-152-32x8d-IN5k": "ImageNetPretrained/25093814/X-152-32x8d-IN5k.pkl",
    }

    C2_DETECTRON_PATH_FORMAT = "{prefix}/{url}/output/train/{dataset}/{type}/model_final.pkl"

    C2_DATASET_COCO = "coco_2014_train%3Acoco_2014_valminusminival"
    C2_DATASET_COCO_KEYPOINTS = "keypoints_coco_2014_train%3Akeypoints_coco_2014_valminusminival"

    # model name -> the part of its url between the prefix and "/output"
    C2_DETECTRON_MODELS = {
        f"{run}/{name}": f"{run}/12_2017_baselines/{name}.yaml.{stamp}"
        for run, name, stamp in [
            ("35857197", "e2e_faster_rcnn_R-50-C4_1x", "01_33_49.iAX0mXvW"),
            ("35857345", "e2e_faster_rcnn_R-50-FPN_1x", "01_36_30.cUF7QR7I"),
            ("35857890", "e2e_faster_rcnn_R-101-FPN_1x", "01_38_50.sNxI7sX7"),
            ("36761737", "e2e_faster_rcnn_X-101-32x8d-FPN_1x", "06_31_39.5MIHi1fZ"),
            ("35858791", "e2e_mask_rcnn_R-50-C4_1x", "01_45_57.ZgkA7hPB"),
            ("35858933", "e2e_mask_rcnn_R-50-FPN_1x", "01_48_14.DzEQe4wC"),
            ("35861795", "e2e_mask_rcnn_R-101-FPN_1x", "02_31_37.KqyEK4tT"),
            ("36761843", "e2e_mask_rcnn_X-101-32x8d-FPN_1x", "06_35_59.RZotkLKI"),
            ("37697547", "e2e_keypoint_rcnn_R-50-FPN_1x", "08_42_54.kdzV35ao"),
            ("35998355", "rpn_R-50-C4_1x", "08_00_43.njH5oD9L"),
            ("35998814", "rpn_R-50-FPN_1x", "08_06_03.Axg0r179"),
        ]
    }
    C2_DETECTRON_MODELS.update(
        {
            "48616381/e2e_mask_rcnn_R-50-FPN_2x_gn": "GN/48616381/04_2018_gn_baselines/e2e_mask_rcnn_R-50-FPN_2x_gn_0416.13_23_38.bTlTI97Q",  # noqa B950
            "36225147/fast_R-50-FPN_1x": "36225147/12_2017_baselines/fast_rcnn_R-50-FPN_1x.yaml.08_39_09.L3obSdQ2",  # noqa B950
        }
    )

    @staticmethod
    def get(name):
        if name.startswith("Caffe2Detectron/COCO"):
            return ModelCatalog._get_c2_detectron_baseline(name)
        if name.startswith("ImageNetPretrained/"):
            return ModelCatalog._get_c2_imagenet_pretrained(name)
        raise RuntimeError("model not present in the catalog: {}".format(name))

    @staticmethod
    def _get_c2_imagenet_pretrained(name):
        model = ModelCatalog.C2_IMAGENET_MODELS[name[len("ImageNetPretrained/") :]]
        return f"{ModelCatalog.S3_C2_DETECTRON_PREFIX}/{model}"

    @staticmethod
    def _get_c2_detectron_baseline(name):
        name = name[len("Caffe2Detectron/COCO/") :]
        url = ModelCatalog.C2_DETECTRON_MODELS[name]
        dataset = ModelCatalog.C2_DATASET_COCO
        if "keypoint_rcnn" in name:
            dataset = ModelCatalog.C2_DATASET_COCO_KEYPOINTS
        return ModelCatalog.C2_DETECTRON_PATH_FORMAT.format(
            prefix=ModelCatalog.S3_C2_DETECTRON_PREFIX,
            url=url,
            type="rpn" if "35998355/rpn_R-50-C4_1x" in name else "generalized_rcnn",
            dataset=dataset,
        )


class ModelCatalogHandler(PathHandler):
    PREFIX = "catalog://"

    def _get_supported_prefixes(self):
        return [self.PREFIX]

    def _get_local_path(self, path, **kwargs):
        url = ModelCatalog.get(path[len(self.PREFIX) :])
        logging.getLogger(__name__).info("Catalog entry {} points to {}".format(path, url))
        return PathManager.get_local_path(url, **kwargs)

    def _open(self, path, mode="r", **kwargs):
        return PathManager.open(self._get_local_path(path), mode, **kwargs)


PathManager.register_handler(ModelCatalogHandler())
