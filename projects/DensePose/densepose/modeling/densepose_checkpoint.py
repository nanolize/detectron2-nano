# Copyright (c) Facebook, Inc. and its affiliates.
from detectron2.checkpoint.detection_checkpoint import DetectionCheckpointer


def _rename_HRNet_weights(weights):
    # Pretrained HRNet weights all have 1956 entries, 1716 of them of the stages.
    keys = weights["model"].keys()
    if len(keys) == 1956 and len([k for k in keys if k.startswith("stage")]) == 1716:
        return {"model": {"backbone.bottom_up." + str(k): v for k, v in weights["model"].items()}}
    return weights


class DensePoseCheckpointer(DetectionCheckpointer):
    def __init__(self, model, save_dir="", *, save_to_disk=None, **checkpointables):
        super().__init__(model, save_dir, save_to_disk=save_to_disk, **checkpointables)

    def _load_file(self, filename: str) -> object:
        return _rename_HRNet_weights(super()._load_file(filename))
