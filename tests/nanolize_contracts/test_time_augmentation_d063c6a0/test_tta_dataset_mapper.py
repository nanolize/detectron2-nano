"""Behavior of DatasetMapperTTA: one dataset dict in, a list of augmented dicts out."""
import numpy as np
import pytest
import torch

from detectron2.config import get_cfg
from detectron2.data.transforms import HFlipTransform, TransformList
from detectron2.modeling import DatasetMapperTTA
from detectron2.modeling import test_time_augmentation as tta_module

DEFAULT_MIN_SIZES = [400, 500, 600, 700, 800, 900, 1000, 1100, 1200]


def make_image(height=6, width=10, dtype=torch.uint8):
    values = torch.arange(3 * height * width) % 251
    return values.reshape(3, height, width).to(dtype)


def make_dict(height=6, width=10, dtype=torch.uint8):
    return {"image": make_image(height, width, dtype), "height": height, "width": width}


def has_flip(transforms):
    return any(isinstance(t, HFlipTransform) for t in transforms.transforms)


def shapes(outputs):
    return [tuple(o["image"].shape) for o in outputs]


def test_both_import_paths_name_the_same_mapper():
    mapper = tta_module.DatasetMapperTTA([8], 20, False)
    assert isinstance(mapper, DatasetMapperTTA)
    assert shapes(mapper(make_dict())) == [(3, 8, 13)]


def test_resize_and_flip_give_two_dicts_per_min_size_in_order():
    outputs = DatasetMapperTTA([8, 12], 20, True)(make_dict())

    assert isinstance(outputs, list)
    assert shapes(outputs) == [(3, 8, 13), (3, 8, 13), (3, 12, 20), (3, 12, 20)]
    assert [has_flip(o["transforms"]) for o in outputs] == [False, True, False, True]
    for out in outputs:
        assert isinstance(out, dict)
        assert sorted(out) == ["height", "image", "transforms", "width"]
        assert isinstance(out["transforms"], TransformList)
        assert isinstance(out["image"], torch.Tensor)
        assert out["image"].dtype == torch.uint8
        assert (out["height"], out["width"]) == (6, 10)
    # the flipped image is the horizontally mirrored resized image
    assert torch.equal(outputs[1]["image"], outputs[0]["image"].flip(2))
    assert torch.equal(outputs[3]["image"], outputs[2]["image"].flip(2))
    assert not torch.equal(outputs[1]["image"], outputs[0]["image"])


def test_without_flip_one_dict_per_min_size():
    outputs = DatasetMapperTTA([8, 12, 7], 20, False)(make_dict())
    assert shapes(outputs) == [(3, 8, 13), (3, 12, 20), (3, 7, 12)]
    assert [has_flip(o["transforms"]) for o in outputs] == [False, False, False]


def test_empty_min_sizes_give_empty_list():
    assert DatasetMapperTTA([], 20, True)(make_dict()) == []
    assert DatasetMapperTTA([], 20, False)(make_dict()) == []


@pytest.mark.parametrize(
    "min_size, max_size, expected",
    [
        (3, 100, (3, 3, 5)),  # downscale: short edge 6 -> 3
        (6, 100, (3, 6, 10)),  # unchanged size
        (12, 20, (3, 12, 20)),  # long edge exactly at max_size
        (12, 19, (3, 11, 19)),  # long edge one above max_size
        (12, 15, (3, 9, 15)),  # capped by max_size
        (7, 11, (3, 7, 11)),
    ],
)
def test_short_edge_resize_is_capped_by_max_size(min_size, max_size, expected):
    outputs = DatasetMapperTTA([min_size], max_size, False)(make_dict())
    assert shapes(outputs) == [expected]


def test_portrait_image_resizes_its_short_edge():
    outputs = DatasetMapperTTA([5], 100, True)(make_dict(height=20, width=10))
    assert shapes(outputs) == [(3, 10, 5), (3, 10, 5)]


def test_same_size_keeps_pixels_and_flip_mirrors_them():
    data = make_dict(dtype=torch.float32)
    outputs = DatasetMapperTTA([6], 100, True)(data)
    assert shapes(outputs) == [(3, 6, 10), (3, 6, 10)]
    assert outputs[0]["image"].dtype == torch.float32
    assert torch.equal(outputs[0]["image"], data["image"])
    assert torch.equal(outputs[1]["image"], data["image"].flip(2))


def test_upscaled_pixel_values_are_bilinear():
    plane = torch.tensor([[0, 100], [200, 250]], dtype=torch.uint8)
    image = torch.stack([plane, plane // 2, plane])
    outputs = DatasetMapperTTA([4], 100, True)({"image": image, "height": 2, "width": 2})

    plain = outputs[0]["image"]
    assert tuple(plain.shape) == (3, 4, 4)
    assert plain[0, 0].tolist() == [0, 25, 75, 100]
    assert plain[0, :, 0].tolist() == [0, 50, 150, 200]
    assert plain[0, 3].tolist() == [200, 213, 238, 250]
    expected = np.array(
        [[0, 25, 75, 100], [50, 72, 116, 138], [150, 166, 197, 213], [200, 213, 238, 250]]
    )
    np.testing.assert_allclose(plain[0].numpy(), expected, atol=1)
    np.testing.assert_allclose(plain[2].numpy(), expected, atol=1)
    np.testing.assert_allclose(plain[1].numpy(), expected / 2.0, atol=1)
    assert outputs[1]["image"][0, 0].tolist() == [100, 75, 25, 0]
    assert torch.equal(outputs[1]["image"], plain.flip(2))


def test_transforms_map_original_coordinates_to_the_augmented_image():
    outputs = DatasetMapperTTA([8], 20, True)(make_dict())
    points = np.array([[10.0, 6.0], [0.0, 0.0], [5.0, 3.0]])

    plain = outputs[0]["transforms"].apply_coords(points.copy())
    np.testing.assert_allclose(plain, [[13.0, 8.0], [0.0, 0.0], [6.5, 4.0]])
    flipped = outputs[1]["transforms"].apply_coords(points.copy())
    np.testing.assert_allclose(flipped, [[0.0, 8.0], [13.0, 0.0], [6.5, 4.0]])


def test_transforms_start_from_the_original_size_when_image_was_resized():
    # "height"/"width" describe a 12x20 original, the given image is 6x10
    data = {"image": make_image(), "height": 12, "width": 20}
    outputs = DatasetMapperTTA([8], 20, True)(data)
    assert shapes(outputs) == [(3, 8, 13), (3, 8, 13)]
    assert [(o["height"], o["width"]) for o in outputs] == [(12, 20), (12, 20)]

    points = np.array([[20.0, 12.0], [0.0, 0.0], [5.0, 3.0]])
    plain = outputs[0]["transforms"].apply_coords(points.copy())
    np.testing.assert_allclose(plain, [[13.0, 8.0], [0.0, 0.0], [3.25, 2.0]])
    flipped = outputs[1]["transforms"].apply_coords(points.copy())
    np.testing.assert_allclose(flipped, [[0.0, 8.0], [13.0, 0.0], [9.75, 2.0]])

    # boxes: original -> augmented and back
    box = outputs[1]["transforms"].apply_box(np.array([[0.0, 0.0, 10.0, 6.0]]))
    np.testing.assert_allclose(box, [[6.5, 0.0, 13.0, 4.0]])
    back = outputs[1]["transforms"].inverse().apply_box(np.array([[0.0, 0.0, 6.5, 4.0]]))
    np.testing.assert_allclose(back, [[10.0, 0.0, 20.0, 6.0]])


def test_input_dict_is_left_untouched_and_other_fields_are_copied():
    data = make_dict()
    data["file_name"] = "some/image.png"
    data["extra"] = {"tags": [1, 2]}
    before = data["image"].clone()

    outputs = DatasetMapperTTA([8], 20, True)(data)

    assert sorted(data) == ["extra", "file_name", "height", "image", "width"]
    assert torch.equal(data["image"], before)
    assert tuple(data["image"].shape) == (3, 6, 10)
    for out in outputs:
        assert out["file_name"] == "some/image.png"
        assert out["extra"] == {"tags": [1, 2]}
    # the copies are deep: changing one output changes neither the input nor the other output
    outputs[0]["extra"]["tags"].append(3)
    outputs[0]["image"].zero_()
    assert data["extra"] == {"tags": [1, 2]}
    assert outputs[1]["extra"] == {"tags": [1, 2]}
    assert torch.equal(data["image"], before)
    assert int(outputs[1]["image"].sum()) > 0


def test_repeated_calls_give_the_same_result():
    mapper = DatasetMapperTTA([8, 12], 20, True)
    data = make_dict()
    first = mapper(data)
    second = mapper(data)
    other = mapper(make_dict(height=10, width=6))

    assert shapes(first) == shapes(second)
    assert len(first) == len(second) == 4
    for a, b in zip(first, second):
        assert torch.equal(a["image"], b["image"])
        assert has_flip(a["transforms"]) == has_flip(b["transforms"])
    # the mapper keeps no state of an earlier image
    assert shapes(other) == [(3, 13, 8), (3, 13, 8), (3, 20, 12), (3, 20, 12)]


def test_from_config_reads_test_aug_settings():
    cfg = get_cfg()
    args = DatasetMapperTTA.from_config(cfg)
    assert sorted(args) == ["flip", "max_size", "min_sizes"]
    assert list(args["min_sizes"]) == DEFAULT_MIN_SIZES
    assert args["max_size"] == 4000
    assert args["flip"] is True

    cfg.merge_from_list(
        ["TEST.AUG.MIN_SIZES", (8, 12), "TEST.AUG.MAX_SIZE", 15, "TEST.AUG.FLIP", False]
    )
    args = tta_module.DatasetMapperTTA.from_config(cfg)
    assert list(args["min_sizes"]) == [8, 12]
    assert args["max_size"] == 15
    assert args["flip"] is False


def test_constructed_from_cfg_behaves_like_explicit_arguments():
    cfg = get_cfg()
    cfg.merge_from_list(["TEST.AUG.MIN_SIZES", (8, 12), "TEST.AUG.MAX_SIZE", 15])
    data = make_dict()

    from_cfg = DatasetMapperTTA(cfg)(data)
    explicit = DatasetMapperTTA(min_sizes=[8, 12], max_size=15, flip=True)(data)

    assert shapes(from_cfg) == [(3, 8, 13), (3, 8, 13), (3, 9, 15), (3, 9, 15)]
    assert shapes(explicit) == shapes(from_cfg)
    for a, b in zip(from_cfg, explicit):
        assert torch.equal(a["image"], b["image"])
        assert has_flip(a["transforms"]) == has_flip(b["transforms"])

    cfg.merge_from_list(["TEST.AUG.FLIP", False])
    assert shapes(DatasetMapperTTA(cfg)(data)) == [(3, 8, 13), (3, 9, 15)]


def test_default_cfg_gives_nine_sizes_with_flip():
    data = {"image": torch.zeros(3, 2, 4, dtype=torch.uint8), "height": 2, "width": 4}
    outputs = DatasetMapperTTA(get_cfg())(data)
    assert len(outputs) == 18
    expected = []
    for size in DEFAULT_MIN_SIZES:
        expected += [(3, size, 2 * size)] * 2
    assert shapes(outputs) == expected
    assert [has_flip(o["transforms"]) for o in outputs] == [False, True] * 9


def test_missing_flip_argument_is_rejected():
    with pytest.raises(TypeError):
        DatasetMapperTTA([8], 20)


@pytest.mark.parametrize("missing", ["image", "height", "width"])
def test_dataset_dict_without_a_required_field_is_rejected(missing):
    data = make_dict()
    del data[missing]
    with pytest.raises(KeyError):
        DatasetMapperTTA([8], 20, True)(data)
