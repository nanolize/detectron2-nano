# Copyright (c) Facebook, Inc. and its affiliates.
from detectron2.data.catalog import Metadata
from detectron2.evaluation.coco_evaluation import COCOEvaluator

from densepose.data.datasets.coco import (
    get_contiguous_id_to_category_id_map,
    maybe_filter_categories_cocoapi,
)


class Detectron2COCOEvaluatorAdapter(COCOEvaluator):
    def __init__(self, dataset_name, output_dir=None, distributed=True):
        super().__init__(dataset_name, output_dir=output_dir, distributed=distributed)
        maybe_filter_categories_cocoapi(dataset_name, self._coco_api)
        for ann in self._coco_api.dataset["annotations"]:
            ann.setdefault("iscrowd", 0)
        if hasattr(self._metadata, "thing_dataset_id_to_contiguous_id"):
            self._maybe_substitute_metadata()

    def _maybe_substitute_metadata(self):
        """Keeps one dataset category per contiguous id, in a copy of the metadata."""
        cont_id_to_cat_id = get_contiguous_id_to_category_id_map(self._metadata)
        cat_id_to_cont_id = self._metadata.thing_dataset_id_to_contiguous_id
        if len(cont_id_to_cat_id) == len(cat_id_to_cont_id):
            return
        injective = {
            cat_id: cont_id
            for cat_id, cont_id in cat_id_to_cont_id.items()
            if cont_id_to_cat_id.get(cont_id) == cat_id
        }
        # Metadata refuses to overwrite an attribute, hence the copy
        metadata = Metadata(name=self._metadata.name)
        for key, value in self._metadata.__dict__.items():
            if key == "thing_dataset_id_to_contiguous_id":
                value = injective
            setattr(metadata, key, value)
        self._metadata = metadata
