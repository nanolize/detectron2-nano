import numpy as np
import pytest
import torch

from detectron2.structures import Boxes
from detectron2.structures.boxes import Boxes as ModuleBoxes


def make_boxes():
    return Boxes(
        torch.tensor(
            [[0.0, 0.0, 2.0, 3.0], [1.0, 1.0, 5.0, 2.0], [-4.0, -2.0, 30.0, 40.0]],
            device="cpu",
        )
    )


def test_class_is_the_same_under_both_public_paths():
    b = ModuleBoxes([[0, 0, 1, 1]])
    assert isinstance(b, Boxes)
    assert isinstance(Boxes([[0, 0, 1, 1]]), ModuleBoxes)
    assert len(b) == 1
    assert b.tensor.tolist() == [[0.0, 0.0, 1.0, 1.0]]


def test_init_from_nested_list_gives_float32_cpu_tensor():
    b = Boxes([[0, 0, 2, 3], [1, 1, 5, 2]])
    assert isinstance(b.tensor, torch.Tensor)
    assert b.tensor.dtype == torch.float32
    assert tuple(b.tensor.shape) == (2, 4)
    assert b.tensor.tolist() == [[0.0, 0.0, 2.0, 3.0], [1.0, 1.0, 5.0, 2.0]]
    assert b.device == torch.device("cpu")


def test_init_from_numpy_array():
    b = Boxes(np.asarray([[1, 2, 3, 4]], dtype=np.float64))
    assert b.tensor.dtype == torch.float32
    assert b.tensor.tolist() == [[1.0, 2.0, 3.0, 4.0]]


@pytest.mark.parametrize("dtype", [torch.int64, torch.float64, torch.float32, torch.uint8])
def test_init_converts_tensor_to_float32(dtype):
    b = Boxes(torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=dtype, device="cpu"))
    assert b.tensor.dtype == torch.float32
    assert b.tensor.tolist() == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    assert len(b) == 2


@pytest.mark.parametrize(
    "empty",
    [[], torch.empty(0), torch.zeros(0, 4), torch.zeros((0, 4), dtype=torch.int64), np.zeros(0)],
)
def test_init_of_empty_input_has_shape_0_by_4(empty):
    b = Boxes(empty)
    assert tuple(b.tensor.shape) == (0, 4)
    assert b.tensor.dtype == torch.float32
    assert len(b) == 0
    assert list(b) == []
    assert tuple(b.area().shape) == (0,)
    assert tuple(b.nonempty().shape) == (0,)
    assert tuple(b.get_centers().shape) == (0, 2)


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(4),
        torch.zeros(2, 5),
        torch.zeros(2, 3),
        torch.zeros(1, 2, 4),
        [1.0, 2.0, 3.0, 4.0],
        [[1.0, 2.0, 3.0, 4.0, 5.0]],
    ],
)
def test_init_rejects_anything_but_an_n_by_4_matrix(bad):
    with pytest.raises(AssertionError):
        Boxes(bad)


def test_len_counts_boxes():
    assert len(make_boxes()) == 3
    assert len(Boxes([[0, 0, 1, 1]])) == 1
    assert len(Boxes([])) == 0


def test_area_is_width_times_height():
    b = Boxes([[0, 0, 2, 3], [1, 1, 1, 5], [1.5, 0.5, 4.0, 2.5], [2, 0, 0, 3], [3, 3, 1, 1]])
    area = b.area()
    assert tuple(area.shape) == (5,)
    # zero width gives 0, one flipped side a negative area, two flipped sides a positive one
    assert area.tolist() == [6.0, 0.0, 5.0, -6.0, 4.0]


def test_clip_limits_x_to_width_and_y_to_height():
    b = Boxes([[-4.0, -2.0, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0], [25.0, 15.0, 26.0, 16.0]])
    result = b.clip((10, 20))  # (height, width)
    assert result is None
    assert b.tensor.tolist() == [
        [0.0, 0.0, 20.0, 10.0],
        [1.0, 2.0, 3.0, 4.0],
        [20.0, 10.0, 20.0, 10.0],
    ]
    assert len(b) == 3
    # a second clip with the same size changes nothing, a smaller size clips further
    b.clip((10, 20))
    assert b.tensor.tolist()[0] == [0.0, 0.0, 20.0, 10.0]
    b.clip((3, 2))
    assert b.tensor.tolist() == [
        [0.0, 0.0, 2.0, 3.0],
        [1.0, 2.0, 2.0, 3.0],
        [2.0, 3.0, 2.0, 3.0],
    ]


def test_clip_keeps_values_on_the_boundary_and_makes_outside_boxes_empty():
    b = Boxes([[0.0, 0.0, 20.0, 10.0], [21.0, 11.0, 25.0, 15.0], [-5.0, -5.0, -1.0, -1.0]])
    b.clip((10, 20))
    assert b.tensor.tolist() == [
        [0.0, 0.0, 20.0, 10.0],
        [20.0, 10.0, 20.0, 10.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    assert b.nonempty().tolist() == [True, False, False]
    assert b.area().tolist() == [200.0, 0.0, 0.0]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_clip_rejects_non_finite_boxes(value):
    b = Boxes([[0.0, 0.0, 1.0, 1.0], [0.0, value, 1.0, 1.0]])
    with pytest.raises(AssertionError, match="Box tensor contains infinite or NaN!"):
        b.clip((10, 10))


def test_clip_of_empty_boxes_stays_empty():
    b = Boxes([])
    b.clip((10, 10))
    assert tuple(b.tensor.shape) == (0, 4)


def test_nonempty_compares_both_sides_with_threshold():
    b = Boxes([[0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 2, 0.5], [0, 0, 3, 3], [2, 2, 1, 1]])
    keep = b.nonempty()
    assert keep.dtype == torch.bool
    assert keep.tolist() == [True, False, True, True, False]
    # a side equal to the threshold counts as empty
    assert b.nonempty(threshold=0.5).tolist() == [True, False, False, True, False]
    assert b.nonempty(threshold=1.0).tolist() == [False, False, False, True, False]
    assert b.nonempty(3.0).tolist() == [False, False, False, False, False]
    assert b.nonempty(threshold=-2.0).tolist() == [True, True, True, True, True]


def test_getitem_int_returns_boxes_with_one_box():
    b = make_boxes()
    one = b[1]
    assert isinstance(one, Boxes)
    assert len(one) == 1
    assert one.tensor.tolist() == [[1.0, 1.0, 5.0, 2.0]]
    assert b[-1].tensor.tolist() == [[-4.0, -2.0, 30.0, 40.0]]
    assert b[0].tensor.tolist() == [[0.0, 0.0, 2.0, 3.0]]
    with pytest.raises(IndexError):
        b[3]


def test_getitem_slice_mask_and_index_tensor():
    b = make_boxes()
    sliced = b[1:]
    assert isinstance(sliced, Boxes)
    assert sliced.tensor.tolist() == [[1.0, 1.0, 5.0, 2.0], [-4.0, -2.0, 30.0, 40.0]]
    assert len(b[:0]) == 0
    assert tuple(b[:0].tensor.shape) == (0, 4)
    assert b[::2].tensor.tolist() == [[0.0, 0.0, 2.0, 3.0], [-4.0, -2.0, 30.0, 40.0]]

    masked = b[torch.tensor([True, False, True])]
    assert isinstance(masked, Boxes)
    assert masked.tensor.tolist() == [[0.0, 0.0, 2.0, 3.0], [-4.0, -2.0, 30.0, 40.0]]
    none = b[torch.tensor([False, False, False])]
    assert len(none) == 0
    assert tuple(none.tensor.shape) == (0, 4)

    picked = b[torch.tensor([2, 0, 0])]
    assert picked.tensor.tolist() == [
        [-4.0, -2.0, 30.0, 40.0],
        [0.0, 0.0, 2.0, 3.0],
        [0.0, 0.0, 2.0, 3.0],
    ]
    assert b[[1]].tensor.tolist() == [[1.0, 1.0, 5.0, 2.0]]
    # the indexed object is unchanged
    assert len(b) == 3


def test_getitem_that_gives_no_matrix_is_rejected():
    b = make_boxes()
    with pytest.raises(
        AssertionError, match="Indexing on Boxes with .* failed to return a matrix!"
    ):
        b[0, 0]
    with pytest.raises(AssertionError, match="failed to return a matrix!"):
        b[:, 0]


def test_nonempty_mask_selects_boxes():
    b = Boxes([[0, 0, 1, 1], [0, 0, 0, 1], [2, 2, 4, 5]])
    kept = b[b.nonempty()]
    assert len(kept) == 2
    assert kept.tensor.tolist() == [[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 4.0, 5.0]]


def test_repr_wraps_the_tensor_text():
    b = Boxes([[0, 0, 1, 1], [2, 2, 4, 5]])
    assert repr(b) == "Boxes(" + str(b.tensor) + ")"
    assert repr(b).startswith("Boxes(tensor([[0., 0., 1., 1.],")
    empty = Boxes([])
    assert repr(empty) == "Boxes(" + str(empty.tensor) + ")"


def test_inside_box_uses_height_width_and_strict_upper_bound():
    b = Boxes(
        [
            [0, 0, 10, 10],  # touches the right and bottom edges of a 10x10 box
            [0, 0, 9.5, 9.5],
            [-1, 0, 5, 5],
            [0, -0.5, 5, 5],
            [0, 0, 15, 5],
            [0, 0, 5, 15],
        ]
    )
    inside = b.inside_box((10, 10))
    assert inside.dtype == torch.bool
    assert inside.tolist() == [False, True, False, False, False, False]
    # box_size is (height, width)
    assert b.inside_box((10, 20)).tolist() == [False, True, False, False, True, False]
    assert b.inside_box((20, 10)).tolist() == [False, True, False, False, False, True]
    # the threshold widens the reference box on every side; the lower bound is inclusive
    assert b.inside_box((10, 10), boundary_threshold=1).tolist() == [
        True,
        True,
        True,
        True,
        False,
        False,
    ]
    assert b.inside_box((10, 10), 6).tolist() == [True, True, True, True, True, True]
    assert tuple(Boxes([]).inside_box((10, 10)).shape) == (0,)


def test_get_centers_gives_n_by_2_xy():
    b = make_boxes()
    centers = b.get_centers()
    assert tuple(centers.shape) == (3, 2)
    assert centers.tolist() == [[1.0, 1.5], [3.0, 1.5], [13.0, 19.0]]


def test_scale_multiplies_x_and_y_in_place():
    b = Boxes([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 0.5, 8.0]])
    result = b.scale(2.0, 3.0)
    assert result is None
    assert b.tensor.tolist() == [[2.0, 6.0, 6.0, 12.0], [-2.0, 0.0, 1.0, 24.0]]
    # scaling again compounds
    b.scale(scale_x=0.5, scale_y=1.0)
    assert b.tensor.tolist() == [[1.0, 6.0, 3.0, 12.0], [-1.0, 0.0, 0.5, 24.0]]
    b.scale(0.0, 0.0)
    assert b.tensor.tolist() == [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    assert b.area().tolist() == [0.0, 0.0]


def test_clone_is_independent_of_the_original():
    b = make_boxes()
    c = b.clone()
    assert isinstance(c, Boxes)
    assert torch.equal(c.tensor, b.tensor)
    c.scale(2.0, 2.0)
    assert c.tensor.tolist()[0] == [0.0, 0.0, 4.0, 6.0]
    assert b.tensor.tolist()[0] == [0.0, 0.0, 2.0, 3.0]
    b.clip((1, 1))
    assert b.tensor.tolist()[0] == [0.0, 0.0, 1.0, 1.0]
    assert c.tensor.tolist()[0] == [0.0, 0.0, 4.0, 6.0]


def test_to_cpu_returns_boxes_with_equal_values():
    b = make_boxes()
    for moved in (b.to(torch.device("cpu")), b.to(device="cpu"), b.to("cpu")):
        assert isinstance(moved, Boxes)
        assert moved.device == torch.device("cpu")
        assert moved.tensor.device.type == "cpu"
        assert moved.tensor.dtype == torch.float32
        assert torch.equal(moved.tensor, b.tensor)
        assert len(moved) == 3
        assert moved.tensor.tolist()[2] == [-4.0, -2.0, 30.0, 40.0]


def test_device_is_the_tensor_device():
    b = Boxes(torch.zeros((2, 4), device="cpu"))
    assert isinstance(b.device, torch.device)
    assert b.device == torch.device("cpu")
    assert b.device.type == "cpu"


def test_iter_yields_one_tensor_of_four_values_per_box():
    b = make_boxes()
    rows = list(b)
    assert len(rows) == 3
    assert all(isinstance(r, torch.Tensor) for r in rows)
    assert [tuple(r.shape) for r in rows] == [(4,), (4,), (4,)]
    assert [r.tolist() for r in rows] == [
        [0.0, 0.0, 2.0, 3.0],
        [1.0, 1.0, 5.0, 2.0],
        [-4.0, -2.0, 30.0, 40.0],
    ]
    # iterating twice gives the same boxes
    assert [r.tolist() for r in b] == [r.tolist() for r in rows]
    x0, y0, x1, y1 = next(iter(b))
    assert (float(x0), float(y0), float(x1), float(y1)) == (0.0, 0.0, 2.0, 3.0)


def test_cat_of_nothing_is_empty_boxes():
    for empty in ([], ()):
        x = Boxes.cat(empty)
        assert isinstance(x, Boxes)
        assert tuple(x.tensor.shape) == (0, 4)
        assert len(x) == 0


def test_cat_concatenates_in_order():
    a = Boxes([[0, 0, 1, 1]])
    b = Boxes([[2, 2, 3, 3], [4, 4, 5, 5]])
    e = Boxes([])
    x = Boxes.cat([a, e, b])
    assert isinstance(x, Boxes)
    assert x.tensor.tolist() == [[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0], [4.0, 4.0, 5.0, 5.0]]
    assert len(x) == 3
    assert Boxes.cat((b, a)).tensor.tolist() == [
        [2.0, 2.0, 3.0, 3.0],
        [4.0, 4.0, 5.0, 5.0],
        [0.0, 0.0, 1.0, 1.0],
    ]
    single = Boxes.cat([a])
    assert single.tensor.tolist() == [[0.0, 0.0, 1.0, 1.0]]
    # also callable on an instance
    assert a.cat([a, a]).tensor.tolist() == [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]]


def test_cat_result_does_not_share_storage_with_inputs():
    a = Boxes([[1.0, 1.0, 2.0, 2.0]])
    x = Boxes.cat([a])
    x.scale(10.0, 10.0)
    assert x.tensor.tolist() == [[10.0, 10.0, 20.0, 20.0]]
    assert a.tensor.tolist() == [[1.0, 1.0, 2.0, 2.0]]
    a.scale(0.5, 0.5)
    assert x.tensor.tolist() == [[10.0, 10.0, 20.0, 20.0]]


def test_cat_rejects_non_sequences_and_non_boxes():
    a = Boxes([[0, 0, 1, 1]])
    with pytest.raises(AssertionError):
        Boxes.cat(a)
    with pytest.raises(AssertionError):
        Boxes.cat(iter([a, a]))
    with pytest.raises(AssertionError):
        Boxes.cat([a, torch.zeros(1, 4)])
    with pytest.raises(AssertionError):
        Boxes.cat([[[0, 0, 1, 1]]])
