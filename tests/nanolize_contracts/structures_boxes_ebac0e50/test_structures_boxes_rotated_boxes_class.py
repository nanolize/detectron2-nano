import math
import pytest
import torch

from detectron2.structures import Boxes, RotatedBoxes
from detectron2.structures.rotated_boxes import RotatedBoxes as ModuleRotatedBoxes


def make_rotated():
    return RotatedBoxes(
        torch.tensor(
            [[5.0, 3.0, 4.0, 2.0, 0.0], [5.0, 3.0, 4.0, 2.0, 90.0], [1.0, 1.0, 2.0, 6.0, -45.0]],
            device="cpu",
        )
    )


def test_class_is_a_boxes_under_both_public_paths():
    r = ModuleRotatedBoxes([[5, 3, 4, 2, 0]])
    assert isinstance(r, RotatedBoxes)
    assert isinstance(RotatedBoxes([[5, 3, 4, 2, 0]]), ModuleRotatedBoxes)
    assert r.tensor.tolist() == [[5.0, 3.0, 4.0, 2.0, 0.0]]
    assert isinstance(r, Boxes)
    assert issubclass(RotatedBoxes, Boxes)
    assert len(r) == 1


def test_init_from_list_and_tensors_gives_float32():
    r = RotatedBoxes([[5, 3, 4, 2, 30]])
    assert r.tensor.dtype == torch.float32
    assert r.tensor.tolist() == [[5.0, 3.0, 4.0, 2.0, 30.0]]
    assert r.device == torch.device("cpu")
    for dtype in (torch.int64, torch.float64, torch.float32):
        r = RotatedBoxes(torch.tensor([[5, 3, 4, 2, 30], [1, 1, 2, 2, -90]], dtype=dtype))
        assert r.tensor.dtype == torch.float32
        assert r.tensor.tolist() == [[5.0, 3.0, 4.0, 2.0, 30.0], [1.0, 1.0, 2.0, 2.0, -90.0]]
        assert len(r) == 2


@pytest.mark.parametrize("empty", [[], torch.empty(0), torch.zeros(0, 5)])
def test_init_of_empty_input_has_shape_0_by_5(empty):
    r = RotatedBoxes(empty)
    assert tuple(r.tensor.shape) == (0, 5)
    assert r.tensor.dtype == torch.float32
    assert len(r) == 0
    assert list(r) == []
    assert tuple(r.area().shape) == (0,)
    assert tuple(r.nonempty().shape) == (0,)
    assert tuple(r.get_centers().shape) == (0, 2)
    assert tuple(r.inside_box((10, 10)).shape) == (0,)


@pytest.mark.parametrize(
    "bad",
    [torch.zeros(5), torch.zeros(2, 4), torch.zeros(2, 6), torch.zeros(1, 2, 5), [[0, 0, 1, 1]]],
)
def test_init_rejects_anything_but_an_n_by_5_matrix(bad):
    with pytest.raises(AssertionError):
        RotatedBoxes(bad)


def test_area_is_width_times_height_whatever_the_angle():
    r = RotatedBoxes([[5, 3, 4, 2, 0], [5, 3, 4, 2, 77], [0, 0, 0, 9, 10], [-3, -3, 1.5, 2, -200]])
    area = r.area()
    assert tuple(area.shape) == (4,)
    assert area.tolist() == [8.0, 8.0, 0.0, 3.0]


def test_normalize_angles_maps_into_minus_180_inclusive_to_180_exclusive():
    angles = [0, 179, 180, -180, 181, -181, 190, 360, 540, -190, -360, 725, -90]
    r = RotatedBoxes([[i, 2 * i, 3.0, 4.0, a] for i, a in enumerate(angles)])
    result = r.normalize_angles()
    assert result is None
    assert tuple(r.tensor.shape) == (len(angles), 5)
    assert r.tensor[:, 4].tolist() == [
        0.0,
        179.0,
        -180.0,
        -180.0,
        -179.0,
        179.0,
        -170.0,
        0.0,
        -180.0,
        170.0,
        0.0,
        5.0,
        -90.0,
    ]
    # center and size are untouched
    assert r.tensor[:, :4].tolist() == [[float(i), 2.0 * i, 3.0, 4.0] for i in range(len(angles))]
    # normalizing again changes nothing
    before = r.tensor.tolist()
    r.normalize_angles()
    assert r.tensor.tolist() == before


def test_clip_clips_horizontal_boxes_like_plain_boxes():
    r = RotatedBoxes(
        [
            [50.0, 50.0, 200.0, 200.0, 0.0],  # larger than the image on all sides
            [0.0, 0.0, 20.0, 10.0, 0.0],  # sticks out at the top left
            [10.0, 10.0, 4.0, 6.0, 0.0],  # fully inside
            [95.0, 45.0, 30.0, 20.0, 0.0],  # sticks out right and bottom
        ]
    )
    result = r.clip((50, 100))  # (height, width)
    assert result is None
    assert r.tensor.tolist() == [
        [50.0, 25.0, 100.0, 50.0, 0.0],
        [5.0, 2.5, 10.0, 5.0, 0.0],
        [10.0, 10.0, 4.0, 6.0, 0.0],
        [90.0, 42.5, 20.0, 15.0, 0.0],
    ]
    assert r.area().tolist() == [5000.0, 50.0, 24.0, 300.0]
    # clipping again with the same size changes nothing
    r.clip((50, 100))
    assert r.tensor.tolist()[3] == [90.0, 42.5, 20.0, 15.0, 0.0]


def test_clip_only_touches_boxes_within_the_angle_threshold():
    rows = [
        [50.0, 50.0, 200.0, 200.0, 1.0],  # on the default threshold: clipped
        [50.0, 50.0, 200.0, 200.0, -1.0],
        [50.0, 50.0, 200.0, 200.0, 1.5],  # beyond it: untouched
        [50.0, 50.0, 200.0, 200.0, -2.0],
        [50.0, 50.0, 200.0, 200.0, 361.0],  # normalized to 1 first, then clipped
        [50.0, 50.0, 200.0, 200.0, 400.0],  # normalized to 40, not clipped
        [50.0, 50.0, 200.0, 200.0, 180.0],  # normalized to -180, not clipped
    ]
    r = RotatedBoxes(rows)
    r.clip((100, 100))
    assert r.tensor.tolist() == [
        [50.0, 50.0, 100.0, 100.0, 1.0],
        [50.0, 50.0, 100.0, 100.0, -1.0],
        [50.0, 50.0, 200.0, 200.0, 1.5],
        [50.0, 50.0, 200.0, 200.0, -2.0],
        [50.0, 50.0, 100.0, 100.0, 1.0],
        [50.0, 50.0, 200.0, 200.0, 40.0],
        [50.0, 50.0, 200.0, 200.0, -180.0],
    ]

    wide = RotatedBoxes(rows)
    wide.clip((100, 100), clip_angle_threshold=40.0)
    assert wide.tensor.tolist() == [
        [50.0, 50.0, 100.0, 100.0, 1.0],
        [50.0, 50.0, 100.0, 100.0, -1.0],
        [50.0, 50.0, 100.0, 100.0, 1.5],
        [50.0, 50.0, 100.0, 100.0, -2.0],
        [50.0, 50.0, 100.0, 100.0, 1.0],
        [50.0, 50.0, 100.0, 100.0, 40.0],
        [50.0, 50.0, 200.0, 200.0, -180.0],
    ]

    strict = RotatedBoxes(rows)
    strict.clip((100, 100), 0.5)
    assert strict.area().tolist() == [40000.0] * 7
    assert strict.tensor[:, 4].tolist() == [1.0, -1.0, 1.5, -2.0, 1.0, 40.0, -180.0]


def test_clip_area_equals_clipped_plain_box_area_at_zero_degrees():
    xywha = [[-20.0, 30.0, 100.0, 40.0, 0.0], [550.0, 480.0, 200.0, 100.0, 0.0]]
    xyxy = [[-70.0, 10.0, 30.0, 50.0], [450.0, 430.0, 650.0, 530.0]]
    rotated = RotatedBoxes(xywha)
    plain = Boxes(xyxy)
    assert rotated.area().tolist() == plain.area().tolist() == [4000.0, 20000.0]
    rotated.clip((500, 600))
    plain.clip((500, 600))
    assert plain.area().tolist() == [1200.0, 10500.0]
    assert rotated.area().tolist() == [1200.0, 10500.0]
    assert rotated.tensor.tolist() == [
        [15.0, 30.0, 30.0, 40.0, 0.0],
        [525.0, 465.0, 150.0, 70.0, 0.0],
    ]


def test_nonempty_compares_width_and_height_with_threshold():
    r = RotatedBoxes(
        [
            [0, 0, 1, 1, 0],
            [0, 0, 0, 1, 30],
            [9, 9, 2, 0.5, -30],
            [0, 0, 3, 3, 90],
            [0, 0, -1, -1, 0],
        ]
    )
    keep = r.nonempty()
    assert keep.dtype == torch.bool
    assert keep.tolist() == [True, False, True, True, False]
    assert r.nonempty(threshold=0.5).tolist() == [True, False, False, True, False]
    assert r.nonempty(1.0).tolist() == [False, False, False, True, False]
    assert r.nonempty(threshold=3.0).tolist() == [False, False, False, False, False]


def test_getitem_int_slice_mask_and_index_tensor():
    r = make_rotated()
    one = r[1]
    assert isinstance(one, RotatedBoxes)
    assert len(one) == 1
    assert one.tensor.tolist() == [[5.0, 3.0, 4.0, 2.0, 90.0]]
    assert r[-1].tensor.tolist() == [[1.0, 1.0, 2.0, 6.0, -45.0]]

    sliced = r[:2]
    assert isinstance(sliced, RotatedBoxes)
    assert sliced.tensor.tolist() == [[5.0, 3.0, 4.0, 2.0, 0.0], [5.0, 3.0, 4.0, 2.0, 90.0]]
    assert tuple(r[3:].tensor.shape) == (0, 5)

    masked = r[torch.tensor([False, False, True])]
    assert isinstance(masked, RotatedBoxes)
    assert masked.tensor.tolist() == [[1.0, 1.0, 2.0, 6.0, -45.0]]
    assert tuple(r[torch.tensor([False, False, False])].tensor.shape) == (0, 5)

    picked = r[torch.tensor([2, 0])]
    assert picked.tensor.tolist() == [[1.0, 1.0, 2.0, 6.0, -45.0], [5.0, 3.0, 4.0, 2.0, 0.0]]
    assert len(r) == 3
    with pytest.raises(IndexError):
        r[3]


def test_getitem_that_gives_no_matrix_is_rejected():
    r = make_rotated()
    with pytest.raises(
        AssertionError, match="Indexing on RotatedBoxes with .* failed to return a matrix!"
    ):
        r[0, 0]
    with pytest.raises(AssertionError, match="failed to return a matrix!"):
        r[:, 4]


def test_len_and_repr():
    r = make_rotated()
    assert len(r) == 3
    assert repr(r) == "RotatedBoxes(" + str(r.tensor) + ")"
    assert repr(r).startswith("RotatedBoxes(tensor([[")
    empty = RotatedBoxes([])
    assert len(empty) == 0
    assert repr(empty) == "RotatedBoxes(" + str(empty.tensor) + ")"


def test_inside_box_uses_the_horizontal_bounding_rectangle():
    r = RotatedBoxes(
        [
            [5.0, 5.0, 4.0, 2.0, 0.0],  # well inside a 10x10 box
            [1.0, 5.0, 2.0, 2.0, 0.0],  # left edge exactly at 0: inside
            [0.5, 5.0, 2.0, 2.0, 0.0],  # left edge at -0.5
            [9.0, 5.0, 2.0, 2.0, 0.0],  # right edge exactly at the width: outside
            [2.0, 5.0, 2.0, 8.0, 0.0],  # upright: inside
            [2.0, 5.0, 2.0, 8.0, 90.0],  # lying down: reaches x = -2
            [5.0, 5.0, 6.0, 6.0, 45.0],  # the diagonal is about 8.49: inside
            [5.0, 5.0, 8.0, 8.0, 45.0],  # the diagonal is about 11.3: outside
        ]
    )
    inside = r.inside_box((10, 10))
    assert inside.dtype == torch.bool
    assert inside.tolist() == [True, True, False, False, True, False, True, False]
    assert r.inside_box((10, 10), boundary_threshold=1).tolist() == [
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        True,
    ]
    assert r.inside_box((10, 10), 3).tolist() == [True] * 8
    # box_size is (height, width)
    tall = RotatedBoxes([[5.0, 10.0, 4.0, 16.0, 0.0]])
    assert tall.inside_box((30, 10)).tolist() == [True]
    assert tall.inside_box((10, 30)).tolist() == [False]


def test_get_centers_gives_first_two_columns():
    r = make_rotated()
    centers = r.get_centers()
    assert tuple(centers.shape) == (3, 2)
    assert centers.tolist() == [[5.0, 3.0], [5.0, 3.0], [1.0, 1.0]]


def test_scale_with_equal_factors_keeps_angles():
    r = RotatedBoxes([[1.0, 2.0, 3.0, 4.0, 30.0], [5.0, 3.0, 4.0, 2.0, -120.0]])
    result = r.scale(2.0, 2.0)
    assert result is None
    expected = torch.tensor([[2.0, 4.0, 6.0, 8.0, 30.0], [10.0, 6.0, 8.0, 4.0, -120.0]])
    assert tuple(r.tensor.shape) == (2, 5)
    assert torch.allclose(r.tensor, expected, atol=1e-4)


def test_scale_with_unequal_factors_follows_the_box_orientation():
    r = RotatedBoxes(
        [
            [1.0, 1.0, 2.0, 4.0, 0.0],  # width along x
            [1.0, 1.0, 2.0, 4.0, 90.0],  # width along y
            [1.0, 1.0, 2.0, 4.0, 180.0],
            [1.0, 1.0, 2.0, 4.0, 45.0],
        ]
    )
    r.scale(2.0, 3.0)
    f = math.sqrt((2.0**2 + 3.0**2) / 2.0)
    expected = torch.tensor(
        [
            [2.0, 3.0, 4.0, 12.0, 0.0],
            [2.0, 3.0, 6.0, 8.0, 90.0],
            [2.0, 3.0, 4.0, 12.0, 180.0],
            [2.0, 3.0, 2.0 * f, 4.0 * f, math.degrees(math.atan2(2.0, 3.0))],
        ]
    )
    assert tuple(r.tensor.shape) == (4, 5)
    # an angle of 180 may come back as -180: compare the angles through sine and cosine
    assert torch.allclose(r.tensor[:, :4], expected[:, :4], atol=1e-4)
    got = r.tensor[:, 4] * math.pi / 180.0
    want = expected[:, 4] * math.pi / 180.0
    assert torch.allclose(torch.cos(got), torch.cos(want), atol=1e-5)
    assert torch.allclose(torch.sin(got), torch.sin(want), atol=1e-5)
    assert r.tensor[3, 4].item() == pytest.approx(33.690068, abs=1e-3)


def test_clone_is_independent_of_the_original():
    r = make_rotated()
    c = r.clone()
    assert isinstance(c, RotatedBoxes)
    assert torch.equal(c.tensor, r.tensor)
    c.scale(2.0, 2.0)
    assert c.tensor.tolist()[0] == pytest.approx([10.0, 6.0, 8.0, 4.0, 0.0], abs=1e-5)
    assert r.tensor.tolist()[0] == [5.0, 3.0, 4.0, 2.0, 0.0]


def test_to_cpu_returns_rotated_boxes_with_equal_values():
    r = make_rotated()
    for moved in (
        r.to(torch.device("cpu")),
        r.to(device="cpu"),
        r.to("cpu", non_blocking=True),
        r.to(torch.device("cpu"), False),
    ):
        assert isinstance(moved, RotatedBoxes)
        assert moved.device == torch.device("cpu")
        assert moved.tensor.dtype == torch.float32
        assert torch.equal(moved.tensor, r.tensor)
        assert moved.tensor.tolist()[2] == [1.0, 1.0, 2.0, 6.0, -45.0]


def test_device_is_the_tensor_device():
    r = RotatedBoxes(torch.zeros((2, 5), device="cpu"))
    assert isinstance(r.device, torch.device)
    assert r.device == torch.device("cpu")


def test_iter_yields_one_tensor_of_five_values_per_box():
    r = make_rotated()
    rows = list(r)
    assert len(rows) == 3
    assert [tuple(row.shape) for row in rows] == [(5,), (5,), (5,)]
    assert [row.tolist() for row in rows] == [
        [5.0, 3.0, 4.0, 2.0, 0.0],
        [5.0, 3.0, 4.0, 2.0, 90.0],
        [1.0, 1.0, 2.0, 6.0, -45.0],
    ]
    assert [row.tolist() for row in r] == [row.tolist() for row in rows]


def test_cat_of_nothing_is_empty_rotated_boxes():
    for empty in ([], ()):
        x = RotatedBoxes.cat(empty)
        assert isinstance(x, RotatedBoxes)
        assert tuple(x.tensor.shape) == (0, 5)
        assert len(x) == 0


def test_cat_concatenates_in_order_without_sharing_storage():
    a = RotatedBoxes([[5.0, 3.0, 4.0, 2.0, 0.0]])
    b = RotatedBoxes([[1.0, 1.0, 2.0, 2.0, 30.0], [2.0, 2.0, 1.0, 1.0, -60.0]])
    x = RotatedBoxes.cat([a, RotatedBoxes([]), b])
    assert isinstance(x, RotatedBoxes)
    assert len(x) == 3
    assert x.tensor.tolist() == [
        [5.0, 3.0, 4.0, 2.0, 0.0],
        [1.0, 1.0, 2.0, 2.0, 30.0],
        [2.0, 2.0, 1.0, 1.0, -60.0],
    ]
    assert RotatedBoxes.cat((b, a)).tensor.tolist()[2] == [5.0, 3.0, 4.0, 2.0, 0.0]
    x.clip((1, 1))
    # the box spans x 3..7 and y 2..4, all beyond the 1x1 image
    assert x.tensor.tolist()[0] == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert a.tensor.tolist() == [[5.0, 3.0, 4.0, 2.0, 0.0]]


def test_cat_rejects_non_sequences_and_plain_boxes():
    a = RotatedBoxes([[5.0, 3.0, 4.0, 2.0, 0.0]])
    with pytest.raises(AssertionError):
        RotatedBoxes.cat(a)
    with pytest.raises(AssertionError):
        RotatedBoxes.cat([a, Boxes([[0.0, 0.0, 1.0, 1.0]])])
    with pytest.raises(AssertionError):
        RotatedBoxes.cat([a, torch.zeros(1, 5)])
