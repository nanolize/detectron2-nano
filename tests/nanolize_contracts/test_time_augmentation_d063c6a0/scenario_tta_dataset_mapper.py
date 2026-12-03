"""Inputs for DatasetMapperTTA and for the checks GeneralizedRCNNWithTTA makes when it is built."""
import numpy as np
import torch

from detectron2.config import get_cfg
from detectron2.data.transforms import HFlipTransform
from detectron2.modeling import DatasetMapperTTA, GeneralizedRCNNWithTTA


def make_dict(height, width, dtype=torch.uint8):
    values = (torch.arange(3 * height * width) * 7) % 251
    return {"image": values.reshape(3, height, width).to(dtype), "height": height, "width": width}


def describe(outputs):
    corners = np.array([[0.0, 0.0], [1.0, 2.0]])
    result = []
    for out in outputs:
        mapped = out["transforms"].apply_coords(corners.copy())
        result.append(
            {
                "keys": sorted(out),
                "shape": list(out["image"].shape),
                "dtype": str(out["image"].dtype),
                "flipped": any(isinstance(t, HFlipTransform) for t in out["transforms"].transforms),
                "mapped_points": [[round(float(v), 4) for v in row] for row in mapped],
            }
        )
    return result


def scenario_landscape_uint8_two_sizes_with_flip():
    return describe(DatasetMapperTTA([4, 9], 30, True)(make_dict(5, 8)))


def scenario_portrait_uint8_one_size_without_flip():
    return describe(DatasetMapperTTA([6], 30, False)(make_dict(8, 4)))


def scenario_min_size_larger_than_max_size():
    return describe(DatasetMapperTTA([20], 10, True)(make_dict(5, 8)))


def scenario_repeated_min_size():
    return describe(DatasetMapperTTA([4, 4], 30, False)(make_dict(5, 8)))


def scenario_height_and_width_larger_than_image():
    data = make_dict(5, 8)
    data["height"], data["width"] = 10, 24
    return describe(DatasetMapperTTA([4], 30, True)(data))


def scenario_extra_fields_are_carried_over():
    data = make_dict(5, 8)
    data["file_name"] = "a.png"
    data["image_id"] = 7
    outputs = DatasetMapperTTA([4], 30, True)(data)
    return [(out["file_name"], out["image_id"], sorted(out)) for out in outputs]


def scenario_empty_min_sizes():
    return DatasetMapperTTA([], 30, True)(make_dict(5, 8))


def scenario_from_config_default_cfg():
    args = DatasetMapperTTA.from_config(get_cfg())
    return {key: list(value) if key == "min_sizes" else value for key, value in args.items()}


def scenario_mapper_from_cfg_with_small_sizes():
    cfg = get_cfg()
    cfg.merge_from_list(["TEST.AUG.MIN_SIZES", (3, 6), "TEST.AUG.MAX_SIZE", 9])
    return describe(DatasetMapperTTA(cfg)(make_dict(5, 8)))


def scenario_dict_without_image():
    return DatasetMapperTTA([4], 30, True)({"height": 5, "width": 8})


def scenario_dict_without_height():
    data = make_dict(5, 8)
    del data["height"]
    return DatasetMapperTTA([4], 30, True)(data)


def scenario_tta_with_linear_layer_as_model():
    return GeneralizedRCNNWithTTA(get_cfg(), torch.nn.Linear(2, 2))


def scenario_tta_with_none_as_model():
    return GeneralizedRCNNWithTTA(get_cfg(), None)
