import numpy as np
import pytest
from PIL import Image

from detectron2.data import transforms as T
from detectron2.data.transforms.transform import (
    ColorTransform,
    ExtentTransform,
    PILColorTransform,
    ResizeTransform,
    RotationTransform,
)


def grid(h, w):
    return np.arange(h * w, dtype=np.uint8).reshape(h, w)


# ---------------------------------------------------------------- ExtentTransform


def test_extent_transform_crops_subregion_at_same_scale():
    img = grid(4, 6)
    tfm = T.ExtentTransform((1, 1, 5, 3), (2, 4))
    out = tfm.apply_image(img)
    assert out.dtype == np.uint8
    assert out.tolist() == [[7, 8, 9, 10], [13, 14, 15, 16]]
    # same for a (H, W, 1) image, which keeps its channel axis
    out1 = tfm.apply_image(img[:, :, None])
    assert out1.shape == (2, 4, 1)
    assert out1[:, :, 0].tolist() == [[7, 8, 9, 10], [13, 14, 15, 16]]
    # and channel by channel for an RGB image
    rgb = np.stack([img, img + 100, img + 200], axis=-1)
    out3 = T.ExtentTransform((1, 1, 3, 3), (2, 2)).apply_image(rgb)
    assert out3.tolist() == [[[7, 107, 207], [8, 108, 208]], [[13, 113, 213], [14, 114, 214]]]


def test_extent_transform_outside_source_is_filled_with_zero_by_default():
    out = T.ExtentTransform((-2, -2, 2, 2), (4, 4)).apply_image(grid(4, 6))
    assert out.tolist() == [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 6, 7]]


def test_extent_transform_segmentation_uses_nearest_and_output_size():
    img = grid(4, 6)
    tfm = T.ExtentTransform((0, 0, 6, 4), (2, 3))
    seg = tfm.apply_segmentation(img)
    assert seg.shape == (2, 3)
    assert seg.tolist() == [[3, 5, 7], [15, 17, 19]]
    # nearest: every output label is a label of the input
    assert set(seg.ravel().tolist()) <= set(img.ravel().tolist())
    assert seg.tolist() == tfm.apply_image(img, interp=Image.NEAREST).tolist()


def test_extent_transform_apply_coords_maps_rect_to_output():
    tfm = T.ExtentTransform((1, 1, 5, 3), (2, 4))
    coords = np.array([[1, 1], [5, 3], [3, 2]], dtype=np.float64)
    out = tfm.apply_coords(coords)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.0, 0.0], [4.0, 2.0], [2.0, 1.0]], atol=1e-6)
    # the input is not modified, also when it is integer
    assert coords.tolist() == [[1.0, 1.0], [5.0, 3.0], [3.0, 2.0]]
    ints = np.array([[1, 1]], dtype=np.int64)
    half = T.ExtentTransform((0, 0, 6, 4), (2, 3)).apply_coords(ints)
    np.testing.assert_allclose(half, [[0.5, 0.5]], atol=1e-6)
    assert ints.tolist() == [[1, 1]]


def test_extent_transform_apply_box_scales_up():
    out = ExtentTransform((0, 0, 6, 4), (8, 12)).apply_box(np.array([[1.0, 1.0, 3.0, 2.0]]))
    np.testing.assert_allclose(out, [[2.0, 2.0, 6.0, 4.0]], atol=1e-6)


# ---------------------------------------------------------------- ResizeTransform


def test_resize_transform_uint8_nearest_upscale_repeats_pixels():
    img = np.array([[0, 100], [200, 50]], dtype=np.uint8)
    out = T.ResizeTransform(2, 2, 4, 4, Image.NEAREST).apply_image(img)
    assert out.dtype == np.uint8
    assert out.tolist() == [
        [0, 0, 100, 100],
        [0, 0, 100, 100],
        [200, 200, 50, 50],
        [200, 200, 50, 50],
    ]


def test_resize_transform_default_interp_is_bilinear_for_uint8_and_float():
    img = np.array([[0, 100], [200, 50]], dtype=np.uint8)
    tfm = T.ResizeTransform(2, 2, 4, 4)
    out = tfm.apply_image(img)
    assert out.tolist() == [
        [0, 25, 75, 100],
        [50, 60, 78, 88],
        [150, 129, 85, 63],
        [200, 163, 88, 50],
    ]
    assert out.tolist() == tfm.apply_image(img, interp=Image.BILINEAR).tolist()
    outf = tfm.apply_image(img.astype(np.float32))
    assert outf.dtype == np.float32
    np.testing.assert_allclose(
        outf,
        [
            [0.0, 25.0, 75.0, 100.0],
            [50.0, 59.375, 78.125, 87.5],
            [150.0, 128.125, 84.375, 62.5],
            [200.0, 162.5, 87.5, 50.0],
        ],
        rtol=1e-5,
        atol=1e-4,
    )


def test_resize_transform_float_images_keep_dtype_and_extra_dims():
    tfm = T.ResizeTransform(4, 6, 2, 3)
    img = grid(4, 6).astype(np.float32)
    out = tfm.apply_image(img)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[3.5, 5.5, 7.5], [15.5, 17.5, 19.5]], rtol=1e-5)
    near = tfm.apply_image(img, interp=Image.NEAREST)
    np.testing.assert_allclose(near, [[0.0, 2.0, 4.0], [12.0, 14.0, 16.0]])

    out64 = T.ResizeTransform(2, 2, 3, 3).apply_image(np.array([[0, 1], [2, 3]], dtype=np.float64))
    assert out64.dtype == np.float64
    np.testing.assert_allclose(out64, [[0.0, 0.5, 1.0], [1.0, 1.5, 2.0], [2.0, 2.5, 3.0]])

    small = T.ResizeTransform(2, 2, 1, 1)
    hwc = small.apply_image(np.arange(12, dtype=np.float32).reshape(2, 2, 3))
    assert hwc.shape == (1, 1, 3)
    np.testing.assert_allclose(hwc, [[[4.5, 5.5, 6.5]]], rtol=1e-5)
    hwcd = small.apply_image(np.arange(24, dtype=np.float32).reshape(2, 2, 3, 2))
    assert hwcd.shape == (1, 1, 3, 2)
    np.testing.assert_allclose(hwcd, [[[[9.0, 10.0], [11.0, 12.0], [13.0, 14.0]]]], rtol=1e-5)
    # a view with negative strides is accepted
    flipped = np.arange(4, dtype=np.float32).reshape(2, 2)[::-1]
    np.testing.assert_allclose(small.apply_image(flipped), [[1.5]], rtol=1e-5)


def test_resize_transform_single_channel_uint8_keeps_channel_axis():
    tfm = T.ResizeTransform(4, 6, 2, 3)
    img = grid(4, 6)
    out = tfm.apply_image(img[:, :, None])
    assert out.shape == (2, 3, 1)
    assert out.dtype == np.uint8
    assert out[:, :, 0].tolist() == tfm.apply_image(img).tolist()


def test_resize_transform_segmentation_is_nearest():
    tfm = T.ResizeTransform(4, 6, 2, 3)
    img = grid(4, 6)
    seg = tfm.apply_segmentation(img)
    assert seg.shape == (2, 3)
    assert seg.tolist() == tfm.apply_image(img, interp=Image.NEAREST).tolist()
    assert seg.tolist() == [[7, 9, 11], [19, 21, 23]]
    # a float32 segmentation picks input values too
    segf = tfm.apply_segmentation(img.astype(np.float32))
    np.testing.assert_allclose(segf, [[0.0, 2.0, 4.0], [12.0, 14.0, 16.0]])


def test_resize_transform_rejects_image_of_other_size():
    tfm = T.ResizeTransform(4, 6, 2, 3)
    with pytest.raises(AssertionError):
        tfm.apply_image(np.zeros((5, 6), dtype=np.uint8))
    with pytest.raises(AssertionError):
        tfm.apply_image(np.zeros((6, 4), dtype=np.float32))


def test_resize_transform_coords_boxes_and_inverse():
    tfm = ResizeTransform(4, 6, 2, 3)
    coords = tfm.apply_coords(np.array([[6.0, 4.0], [3.0, 1.0], [0.0, 0.0]]))
    np.testing.assert_allclose(coords, [[3.0, 2.0], [1.5, 0.5], [0.0, 0.0]])
    np.testing.assert_allclose(tfm.apply_box(np.array([[0.0, 0.0, 6.0, 4.0]])), [[0.0, 0.0, 3.0, 2.0]])

    inv = tfm.inverse()
    assert isinstance(inv, T.ResizeTransform)
    assert inv.apply_image(np.zeros((2, 3), dtype=np.uint8)).shape == (4, 6)
    np.testing.assert_allclose(inv.apply_coords(np.array([[3.0, 2.0], [1.5, 0.5]])), [[6.0, 4.0], [3.0, 1.0]])
    with pytest.raises(AssertionError):
        inv.apply_image(np.zeros((4, 6), dtype=np.uint8))
    # the inverse keeps the interpolation
    img = np.array([[0, 100], [200, 50]], dtype=np.uint8)
    back = T.ResizeTransform(4, 4, 2, 2, Image.NEAREST).inverse().apply_image(img)
    assert back.tolist() == [
        [0, 0, 100, 100],
        [0, 0, 100, 100],
        [200, 200, 50, 50],
        [200, 200, 50, 50],
    ]


def test_resize_and_flip_handle_rotated_boxes():
    boxes = np.array([[5.0, 5.0, 4.0, 2.0, 90.0], [5.0, 5.0, 4.0, 2.0, 0.0], [5.0, 5.0, 4.0, 2.0, 45.0]])
    out = T.ResizeTransform(10, 10, 20, 10).apply_rotated_box(boxes)
    np.testing.assert_allclose(
        out,
        [
            [5.0, 10.0, 8.0, 2.0, 90.0],
            [5.0, 10.0, 4.0, 4.0, 0.0],
            [5.0, 10.0, 6.324555320336758, 3.1622776601683795, 26.56505117707799],
        ],
        rtol=1e-9,
        atol=1e-9,
    )
    same_scale = T.ResizeTransform(4, 6, 8, 12).apply_rotated_box(np.array([[3.0, 2.0, 2.0, 1.0, 30.0]]))
    np.testing.assert_allclose(same_scale, [[6.0, 4.0, 4.0, 2.0, 30.0]], rtol=1e-9)
    flipped = T.HFlipTransform(10).apply_rotated_box(np.array([[3.0, 2.0, 2.0, 1.0, 30.0]]))
    np.testing.assert_allclose(flipped, [[7.0, 2.0, 2.0, 1.0, -30.0]])
    kept = T.NoOpTransform().apply_rotated_box(np.array([[3.0, 2.0, 2.0, 1.0, 30.0]]))
    np.testing.assert_allclose(kept, [[3.0, 2.0, 2.0, 1.0, 30.0]])


# ---------------------------------------------------------------- RotationTransform


@pytest.mark.parametrize(
    "angle, expected",
    [
        (90, [[3, 7, 11], [2, 6, 10], [1, 5, 9], [0, 4, 8]]),
        (180, [[11, 10, 9, 8], [7, 6, 5, 4], [3, 2, 1, 0]]),
        (270, [[8, 4, 0], [9, 5, 1], [10, 6, 2], [11, 7, 3]]),
        (-90, [[8, 4, 0], [9, 5, 1], [10, 6, 2], [11, 7, 3]]),
    ],
)
def test_rotation_transform_right_angles_expand(angle, expected):
    img = grid(3, 4)
    tfm = T.RotationTransform(3, 4, angle)
    assert tfm.apply_image(img).tolist() == expected
    assert tfm.apply_segmentation(img).tolist() == expected


@pytest.mark.parametrize("angle", [0, 360, 720, -360])
def test_rotation_transform_full_turns_leave_inputs_alone(angle):
    img = grid(3, 4)
    tfm = T.RotationTransform(3, 4, angle)
    assert tfm.apply_image(img).tolist() == img.tolist()
    out = tfm.apply_coords([[0, 0], [4, 3], [2, 1.5]])
    assert isinstance(out, np.ndarray)
    assert out.tolist() == [[0.0, 0.0], [4.0, 3.0], [2.0, 1.5]]
    # an image of another size is not even looked at
    other = np.zeros((7, 2), dtype=np.uint8)
    assert tfm.apply_image(other).shape == (7, 2)


def test_rotation_transform_coords():
    pts = [[0, 0], [4, 3], [2, 1.5]]
    np.testing.assert_allclose(
        T.RotationTransform(3, 4, 90).apply_coords(pts), [[0.0, 4.0], [3.0, 0.0], [1.5, 2.0]], atol=1e-9
    )
    np.testing.assert_allclose(
        T.RotationTransform(3, 4, 180).apply_coords(pts), [[4.0, 3.0], [0.0, 0.0], [2.0, 1.5]], atol=1e-9
    )
    np.testing.assert_allclose(
        T.RotationTransform(3, 4, 270).apply_coords(pts), [[3.0, 0.0], [0.0, 4.0], [1.5, 2.0]], atol=1e-9
    )
    # without expand the image centre stays where it is
    np.testing.assert_allclose(
        T.RotationTransform(3, 4, 90, expand=False).apply_coords(pts),
        [[0.5, 3.5], [3.5, -0.5], [2.0, 1.5]],
        atol=1e-9,
    )
    # a given centre is the fixed point when the image is not expanded
    np.testing.assert_allclose(
        T.RotationTransform(3, 4, 90, expand=False, center=(0, 0)).apply_coords(pts),
        [[0.0, 0.0], [3.0, -4.0], [1.5, -2.0]],
        atol=1e-9,
    )


def test_rotation_transform_empty_inputs_pass_through():
    tfm = RotationTransform(3, 4, 90)
    out = tfm.apply_coords(np.zeros((0, 2)))
    assert out.shape == (0, 2)
    assert tfm.apply_image(np.zeros((0, 4), dtype=np.uint8)).shape == (0, 4)


def test_rotation_transform_output_size():
    assert T.RotationTransform(10, 20, 45).apply_image(np.zeros((10, 20, 3), dtype=np.uint8)).shape == (21, 21, 3)
    assert T.RotationTransform(10, 20, 30).apply_image(np.zeros((10, 20), dtype=np.uint8)).shape == (19, 22)
    assert T.RotationTransform(10, 20, 30, expand=False).apply_image(np.zeros((10, 20), dtype=np.uint8)).shape == (10, 20)
    with pytest.raises(AssertionError):
        T.RotationTransform(3, 4, 90).apply_image(np.zeros((4, 4), dtype=np.uint8))


def test_rotation_transform_segmentation_keeps_labels():
    img = grid(3, 4) + 20
    seg = T.RotationTransform(3, 4, 45).apply_segmentation(img)
    assert seg.shape == (5, 5)
    # nearest neighbour: only input labels and the zero border appear
    assert set(seg.ravel().tolist()) <= set(img.ravel().tolist()) | {0}


def test_rotation_transform_create_rotation_matrix():
    tfm = T.RotationTransform(3, 4, 90)
    rm = tfm.create_rotation_matrix()
    assert rm.shape == (2, 3)
    np.testing.assert_allclose(rm, [[0.0, 1.0, 0.0], [-1.0, 0.0, 4.0]], atol=1e-9)
    np.testing.assert_allclose(tfm.create_rotation_matrix(offset=-0.5), [[0.0, 1.0, 0.0], [-1.0, 0.0, 3.0]], atol=1e-9)
    np.testing.assert_allclose(
        T.RotationTransform(3, 4, 90, expand=False).create_rotation_matrix(),
        [[0.0, 1.0, 0.5], [-1.0, 0.0, 3.5]],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        T.RotationTransform(10, 20, 45).create_rotation_matrix(),
        [
            [0.7071067811865476, 0.7071067811865475, -0.10660171779821281],
            [-0.7071067811865475, 0.7071067811865476, 14.035533905932738],
        ],
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        T.RotationTransform(10, 20, 30, expand=False, center=(5, 5)).create_rotation_matrix(offset=1),
        [
            [0.8660254037844387, 0.49999999999999994, -2.196152422706632],
            [-0.49999999999999994, 0.8660254037844387, 3.803847577293367],
        ],
        rtol=1e-9,
        atol=1e-9,
    )


def test_rotation_transform_inverse():
    img = grid(3, 4)
    tfm = T.RotationTransform(3, 4, 90)
    inv = tfm.inverse()
    assert isinstance(inv, T.TransformList)
    assert inv.apply_image(tfm.apply_image(img)).tolist() == img.tolist()
    pts = [[0, 0], [4, 3], [1, 2]]
    np.testing.assert_allclose(inv.apply_coords(tfm.apply_coords(pts)), pts, atol=1e-9)

    tfm30 = T.RotationTransform(10, 20, 30)
    inv30 = tfm30.inverse()
    rotated = tfm30.apply_image(np.zeros((10, 20), dtype=np.uint8))
    assert inv30.apply_image(rotated).shape == (10, 20)

    with pytest.raises(NotImplementedError):
        T.RotationTransform(3, 4, 90, expand=False).inverse()


# ---------------------------------------------------------------- colour transforms


def test_color_transform_applies_op_to_image_only():
    tfm = T.ColorTransform(lambda x: x * 2)
    assert isinstance(tfm, T.Transform)
    assert tfm.apply_image(np.array([[1, 2]], dtype=np.uint8)).tolist() == [[2, 4]]
    coords = np.array([[1.0, 2.0]])
    assert tfm.apply_coords(coords).tolist() == [[1.0, 2.0]]
    assert tfm.apply_segmentation(np.array([[1, 2]], dtype=np.uint8)).tolist() == [[1, 2]]
    assert tfm.apply_box(np.array([[1.0, 2.0, 3.0, 4.0]])).tolist() == [[1.0, 2.0, 3.0, 4.0]]
    inv = tfm.inverse()
    assert isinstance(inv, T.NoOpTransform)
    assert inv.apply_image(np.array([[2, 4]], dtype=np.uint8)).tolist() == [[2, 4]]


@pytest.mark.parametrize("cls", [ColorTransform, PILColorTransform, T.ColorTransform, T.PILColorTransform])
@pytest.mark.parametrize("op", [3, "x", None])
def test_color_transforms_reject_non_callable_op(cls, op):
    with pytest.raises(ValueError, match="op parameter should be callable"):
        cls(op)


def test_pil_color_transform_hands_op_a_pil_image():
    seen = []

    def op(im):
        seen.append((isinstance(im, Image.Image), im.size, im.mode))
        return im.point(lambda v: 255 - v)

    tfm = T.PILColorTransform(op)
    assert isinstance(tfm, T.ColorTransform)
    out = tfm.apply_image(np.array([[1, 2, 3]], dtype=np.uint8))
    assert isinstance(out, np.ndarray)
    assert out.tolist() == [[254, 253, 252]]
    assert seen == [(True, (3, 1), "L")]
    rgb = tfm.apply_image(np.full((2, 3, 3), 5, dtype=np.uint8))
    assert rgb.shape == (2, 3, 3)
    assert rgb.tolist() == np.full((2, 3, 3), 250).tolist()
    assert seen[1] == (True, (3, 2), "RGB")
    # geometry is untouched and the inverse is a no-op
    assert tfm.apply_coords(np.array([[1.0, 2.0]])).tolist() == [[1.0, 2.0]]
    assert tfm.apply_segmentation(np.array([[1, 2]], dtype=np.uint8)).tolist() == [[1, 2]]
    assert isinstance(tfm.inverse(), T.NoOpTransform)
