import json
import math
import numpy as np
import pytest
import torch

from detectron2.structures import BoxMode


def test_boxmode_members_are_ints_with_fixed_values():
    assert int(BoxMode.XYXY_ABS) == 0
    assert int(BoxMode.XYWH_ABS) == 1
    assert int(BoxMode.XYXY_REL) == 2
    assert int(BoxMode.XYWH_REL) == 3
    assert int(BoxMode.XYWHA_ABS) == 4
    assert len(BoxMode) == 5
    assert isinstance(BoxMode.XYWH_ABS, int)
    assert BoxMode.XYWH_ABS == 1
    assert BoxMode(4) == BoxMode.XYWHA_ABS
    assert BoxMode["XYXY_REL"] == BoxMode.XYXY_REL
    assert json.loads(json.dumps({"box_mode": BoxMode.XYWH_REL})) == {"box_mode": 3}
    with pytest.raises(ValueError):
        BoxMode(5)
    # the members are usable as the modes of a conversion
    assert BoxMode.convert([1, 2, 3, 4], BoxMode(0), BoxMode(1)) == [1, 2, 2, 2]


@pytest.mark.parametrize("tp", [list, tuple])
def test_xyxy_to_xywh_single_box_keeps_container_type(tp):
    out = BoxMode.convert(tp([5.0, 5.0, 10.0, 12.0]), BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
    assert isinstance(out, tp)
    assert out == tp([5.0, 5.0, 5.0, 7.0])
    assert all(isinstance(v, float) for v in out)


@pytest.mark.parametrize("tp", [list, tuple])
def test_xywh_to_xyxy_single_box(tp):
    out = BoxMode.convert(tp([5.0, 6.0, 5.0, 7.0]), BoxMode.XYWH_ABS, BoxMode.XYXY_ABS)
    assert isinstance(out, tp)
    assert out == tp([5.0, 6.0, 10.0, 13.0])


def test_single_box_of_ints_stays_ints_and_modes_may_be_plain_ints():
    out = BoxMode.convert([1, 2, 3, 4], 0, 1)
    assert out == [1, 2, 2, 2]
    assert all(isinstance(v, int) for v in out)
    back = BoxMode.convert(out, 1, 0)
    assert back == [1, 2, 3, 4]


def test_single_box_input_is_not_modified():
    box = [5.0, 5.0, 10.0, 10.0]
    out = BoxMode.convert(box, BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
    assert out == [5.0, 5.0, 5.0, 5.0]
    assert box == [5.0, 5.0, 10.0, 10.0]


def test_same_mode_returns_the_box_unchanged_for_every_mode():
    for mode in BoxMode:
        assert BoxMode.convert([1, 2, 3, 4], mode, mode) == [1, 2, 3, 4]
    assert BoxMode.convert((1.5, 2.5, 3.5, 4.5, 30.0), BoxMode.XYWHA_ABS, BoxMode.XYWHA_ABS) == (
        1.5,
        2.5,
        3.5,
        4.5,
        30.0,
    )
    arr = np.asarray([[1, 2, 3, 4]])
    out = BoxMode.convert(arr, BoxMode.XYWH_ABS, BoxMode.XYWH_ABS)
    assert isinstance(out, np.ndarray)
    assert out.tolist() == [[1, 2, 3, 4]]
    t = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    out = BoxMode.convert(t, BoxMode.XYXY_ABS, BoxMode.XYXY_ABS)
    assert isinstance(out, torch.Tensor)
    assert out.tolist() == [[1.0, 2.0, 3.0, 4.0]]


def test_same_mode_box_gives_center_of_xyxy_annotation():
    # the part of gen_crop_transform_with_instance that this leaf computes: the
    # annotation's box in XYXY_ABS, from which the center (55, 55) is taken
    instance = {"bbox": [10, 10, 100, 100], "bbox_mode": BoxMode.XYXY_ABS}
    bbox = BoxMode.convert(instance["bbox"], instance["bbox_mode"], BoxMode.XYXY_ABS)
    assert list(bbox) == [10, 10, 100, 100]
    assert (bbox[0] + bbox[2]) * 0.5 == 55
    assert (bbox[1] + bbox[3]) * 0.5 == 55
    # the same annotation given as XYWH_ABS has the same center
    wh = {"bbox": [10, 10, 90, 90], "bbox_mode": BoxMode.XYWH_ABS}
    bbox = BoxMode.convert(wh["bbox"], wh["bbox_mode"], BoxMode.XYXY_ABS)
    assert bbox == [10, 10, 100, 100]


@pytest.mark.parametrize("bad", [[], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
def test_single_box_must_have_four_or_five_values(bad):
    with pytest.raises(AssertionError, match="k == 4 or 5"):
        BoxMode.convert(bad, BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)


def test_nested_list_is_rejected():
    with pytest.raises(AssertionError, match="k-tuple/list or an Nxk array/tensor"):
        BoxMode.convert([[5.0, 5.0, 10.0, 10.0]], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)


@pytest.mark.parametrize(
    "from_mode, to_mode",
    [
        (BoxMode.XYXY_REL, BoxMode.XYXY_ABS),
        (BoxMode.XYWH_REL, BoxMode.XYWH_ABS),
        (BoxMode.XYXY_ABS, BoxMode.XYXY_REL),
        (BoxMode.XYWH_ABS, BoxMode.XYWH_REL),
        (BoxMode.XYXY_REL, BoxMode.XYWH_REL),
    ],
)
def test_relative_modes_are_not_supported(from_mode, to_mode):
    with pytest.raises(AssertionError, match="Relative mode not yet supported!"):
        BoxMode.convert([0.1, 0.2, 0.3, 0.4], from_mode, to_mode)


@pytest.mark.parametrize(
    "box, from_mode, to_mode",
    [
        ([1.0, 2.0, 3.0, 4.0], BoxMode.XYXY_ABS, BoxMode.XYWHA_ABS),
        ([1.0, 2.0, 3.0, 4.0, 0.0], BoxMode.XYWHA_ABS, BoxMode.XYWH_ABS),
    ],
)
def test_unsupported_conversion_raises_not_implemented(box, from_mode, to_mode):
    with pytest.raises(NotImplementedError, match="is not supported yet"):
        BoxMode.convert(box, from_mode, to_mode)


def test_xywha_to_xyxy_needs_five_columns():
    with pytest.raises(AssertionError, match="must be 5 for XYWHA format"):
        BoxMode.convert([50.0, 50.0, 30.0, 20.0], BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS)
    with pytest.raises(AssertionError, match="must be 5 for XYWHA format"):
        BoxMode.convert(torch.zeros(2, 4), BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS)


def test_array_xyxy_to_xywh_keeps_dtype_shape_and_input():
    box = np.asarray([[5, 5, 10, 10], [1, 1, 2, 3]])
    out = BoxMode.convert(box, BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
    assert isinstance(out, np.ndarray)
    assert out.dtype == box.dtype
    assert out.shape == (2, 4)
    assert out.tolist() == [[5, 5, 5, 5], [1, 1, 1, 2]]
    assert box.tolist() == [[5, 5, 10, 10], [1, 1, 2, 3]]


def test_array_xywh_to_xyxy_float32():
    box = np.asarray([[5, 5, 5, 5], [1.5, 1, 1, 2]], dtype=np.float32)
    out = BoxMode.convert(box, BoxMode.XYWH_ABS, BoxMode.XYXY_ABS)
    assert out.dtype == np.float32
    assert out.tolist() == [[5.0, 5.0, 10.0, 10.0], [1.5, 1.0, 2.5, 3.0]]
    assert box.tolist() == [[5.0, 5.0, 5.0, 5.0], [1.5, 1.0, 1.0, 2.0]]


def test_tensor_xyxy_to_xywh_keeps_dtype_shape_and_input():
    box = torch.tensor([[5, 5, 10, 10], [1, 1, 2, 3]], device="cpu")
    out = BoxMode.convert(box, BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
    assert isinstance(out, torch.Tensor)
    assert out.dtype == box.dtype
    assert tuple(out.shape) == (2, 4)
    assert out.tolist() == [[5, 5, 5, 5], [1, 1, 1, 2]]
    assert box.tolist() == [[5, 5, 10, 10], [1, 1, 2, 3]]


def test_tensor_round_trip_between_xyxy_and_xywh():
    box = torch.tensor([[0.5, 1.0, 4.0, 9.0], [-3.0, -2.0, 1.0, 2.0]], device="cpu")
    wh = BoxMode.convert(box, BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
    assert wh.tolist() == [[0.5, 1.0, 3.5, 8.0], [-3.0, -2.0, 4.0, 4.0]]
    back = BoxMode.convert(wh, BoxMode.XYWH_ABS, BoxMode.XYXY_ABS)
    assert back.tolist() == box.tolist()


def test_tensor_with_no_rows_converts_to_no_rows():
    out = BoxMode.convert(torch.zeros(0, 4), BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
    assert tuple(out.shape) == (0, 4)
    out = BoxMode.convert(torch.zeros(0, 5), BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS)
    assert tuple(out.shape) == (0, 4)
    out = BoxMode.convert(torch.zeros(0, 4), BoxMode.XYWH_ABS, BoxMode.XYWHA_ABS)
    assert tuple(out.shape) == (0, 5)


@pytest.mark.parametrize("tp", [list, tuple])
def test_xywha_to_xyxy_single_horizontal_box(tp):
    out = BoxMode.convert(tp([50, 50, 30, 20, 0]), BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS)
    assert isinstance(out, tp)
    assert out == tp([35, 40, 65, 60])
    assert len(out) == 4


def test_xywha_to_xyxy_is_the_horizontal_bounding_rectangle():
    for dtype in [np.float64, np.float32]:
        box = np.asarray(
            [
                [50, 50, 30, 20, 0],
                [50, 50, 30, 20, 90],
                [50, 50, 30, 20, -90],
                [50, 50, 30, 20, 180],
                [1, 1, math.sqrt(2), math.sqrt(2), -45],
                [0, 0, 4, 2, 30],
            ],
            dtype=dtype,
        )
        out = BoxMode.convert(box, BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS)
        assert out.dtype == box.dtype
        assert out.shape == (6, 4)
        half_w = (4 * math.cos(math.pi / 6) + 2 * math.sin(math.pi / 6)) / 2
        half_h = (2 * math.cos(math.pi / 6) + 4 * math.sin(math.pi / 6)) / 2
        expected = np.asarray(
            [
                [35, 40, 65, 60],
                [40, 35, 60, 65],
                [40, 35, 60, 65],
                [35, 40, 65, 60],
                [0, 0, 2, 2],
                [-half_w, -half_h, half_w, half_h],
            ],
            dtype=dtype,
        )
        np.testing.assert_allclose(out, expected, atol=1e-5)
        # the input keeps its five columns
        assert box.shape == (6, 5)
        assert box[1].tolist() == [50, 50, 30, 20, 90]


def test_xywha_to_xyxy_tensor_keeps_dtype():
    for dtype in [torch.float32, torch.float64]:
        box = torch.tensor(
            [[50, 50, 30, 20, 0], [50, 50, 30, 20, 90], [1, 1, math.sqrt(2), math.sqrt(2), -45]],
            dtype=dtype,
            device="cpu",
        )
        out = BoxMode.convert(box, BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS)
        assert out.dtype == dtype
        assert tuple(out.shape) == (3, 4)
        expected = torch.tensor([[35, 40, 65, 60], [40, 35, 60, 65], [0, 0, 2, 2]], dtype=dtype)
        assert torch.allclose(out, expected, atol=1e-6)
        assert tuple(box.shape) == (3, 5)


@pytest.mark.parametrize("tp", [list, tuple])
def test_xywh_to_xywha_single_box_appends_zero_angle(tp):
    out = BoxMode.convert(tp([50, 50, 30, 20]), BoxMode.XYWH_ABS, BoxMode.XYWHA_ABS)
    assert isinstance(out, tp)
    assert out == tp([65, 60, 30, 20, 0])
    assert len(out) == 5


def test_xywh_to_xywha_moves_corner_to_center():
    for dtype in [np.float64, np.float32]:
        box = np.asarray([[30, 40, 70, 60], [30, 40, 60, 70], [-1, -1, 2, 2]], dtype=dtype)
        out = BoxMode.convert(box, BoxMode.XYWH_ABS, BoxMode.XYWHA_ABS)
        assert out.dtype == box.dtype
        assert out.shape == (3, 5)
        expected = [[65, 70, 70, 60, 0], [60, 75, 60, 70, 0], [0, 0, 2, 2, 0]]
        np.testing.assert_allclose(out, np.asarray(expected, dtype=dtype), atol=1e-6)
        assert box.shape == (3, 4)
    t = torch.tensor([[30.0, 40.0, 70.0, 60.0]], dtype=torch.float32, device="cpu")
    out = BoxMode.convert(t, BoxMode.XYWH_ABS, BoxMode.XYWHA_ABS)
    assert out.dtype == torch.float32
    assert out.tolist() == [[65.0, 70.0, 70.0, 60.0, 0.0]]
    assert t.tolist() == [[30.0, 40.0, 70.0, 60.0]]


def test_xywh_to_xywha_then_to_xyxy_matches_direct_conversion():
    box = [3.0, 4.0, 10.0, 6.0]
    rotated = BoxMode.convert(box, BoxMode.XYWH_ABS, BoxMode.XYWHA_ABS)
    assert rotated == [8.0, 7.0, 10.0, 6.0, 0.0]
    via_rotated = BoxMode.convert(rotated, BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS)
    direct = BoxMode.convert(box, BoxMode.XYWH_ABS, BoxMode.XYXY_ABS)
    assert direct == [3.0, 4.0, 13.0, 10.0]
    assert via_rotated == pytest.approx(direct, abs=1e-9)
