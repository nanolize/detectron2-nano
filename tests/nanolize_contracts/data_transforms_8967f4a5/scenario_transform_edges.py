import numpy as np

from detectron2.data import transforms as T


def scenario_repr_of_every_builtin_augmentation():
    augs = [
        T.RandomFlip(0.1, horizontal=False, vertical=True),
        T.Resize((3, 4)),
        T.ResizeShortestEdge((4, 8), max_size=10, sample_style="choice"),
        T.ResizeScale(0.1, 2.0, 16, 32),
        T.RandomRotation([-10, 10], expand=False, center=[[0.25, 0.25], [0.75, 0.75]]),
        T.FixedSizeCrop((3, 4), pad=False, seg_pad_value=0),
        T.RandomCrop("absolute_range", (3, 9)),
        T.RandomCrop_CategoryAreaConstraint("relative", (0.5, 0.5), 0.9, 255),
        T.RandomExtent((0.5, 1.5), (0.1, 0.2)),
        T.RandomContrast(0.5, 1.5),
        T.RandomBrightness(0.5, 1.5),
        T.RandomSaturation(0.5, 1.5),
        T.RandomLighting(0.25),
        T.RandomResize([(2, 3), (4, 5)]),
    ]
    return [repr(a) for a in augs]


def scenario_repr_of_augmentation_list_with_transforms():
    return str(T.AugmentationList([T.HFlipTransform(5), T.RandomCrop("relative", (0.5, 0.5)), T.Resize(7)]))


def scenario_random_apply_prob_above_one():
    return T.RandomApply(T.NoOpTransform(), prob=1.01)


def scenario_random_flip_both_directions():
    return T.RandomFlip(horizontal=True, vertical=True)


def scenario_random_flip_no_direction():
    return T.RandomFlip(horizontal=False, vertical=False)


def scenario_resize_shortest_edge_three_values_in_range_style():
    return T.ResizeShortestEdge([1, 2, 3])


def scenario_color_transform_non_callable_op():
    return T.ColorTransform(5)


def scenario_aug_input_from_a_list():
    return T.AugInput([[1, 2], [3, 4]])


def scenario_random_saturation_on_grey_image():
    return T.RandomSaturation(0.5, 1.5).get_transform(np.zeros((2, 2), dtype=np.uint8))


def scenario_get_output_shape_table():
    cases = [(480, 640, 800, 1333), (100, 1000, 800, 1333), (5, 5, 7, 6), (3, 9, 1, 100), (7, 3, 10, 12)]
    return [list(T.ResizeShortestEdge.get_output_shape(*c)) for c in cases]


def scenario_relative_crop_sizes_table():
    cases = [((0.5, 0.5), (5, 7)), ((0.3, 0.9), (10, 10)), ((1.0, 0.1), (4, 4)), ((0.05, 0.05), (9, 9))]
    return [list(T.RandomCrop("relative", c).get_crop_size(s)) for c, s in cases]


def scenario_rotation_matrix_for_60_degrees_no_expand():
    rm = T.RotationTransform(6, 8, 60, expand=False).create_rotation_matrix()
    return [[round(float(v), 6) + 0.0 for v in row] for row in rm]


def scenario_rotation_expand_shapes_for_angles():
    img = np.zeros((6, 8), dtype=np.uint8)
    return [list(T.RotationTransform(6, 8, a).apply_image(img).shape) for a in (15, 45, 60, 90, 135, 200)]


def scenario_extent_coords_shifted_rect():
    out = T.ExtentTransform((2, 1, 10, 5), (8, 4)).apply_coords(np.array([[2.0, 1.0], [10.0, 5.0], [0.0, 0.0]]))
    return [[round(float(v), 4) + 0.0 for v in row] for row in out]


def scenario_fixed_size_crop_then_pad_on_small_image():
    image = np.arange(6, dtype=np.uint8).reshape(2, 3)
    tfms = T.FixedSizeCrop((3, 5), pad_value=1.0, seg_pad_value=2).get_transform(image)
    return [tfms.apply_image(image).tolist(), tfms.apply_segmentation(image).tolist()]


def scenario_resize_twice_then_inverse_coords():
    inp = T.AugInput(np.zeros((4, 6), dtype=np.uint8), boxes=np.array([[0.0, 0.0, 6.0, 4.0]]))
    tfms = inp.apply_augmentations([T.Resize((8, 3)), T.Resize((2, 2))])
    back = tfms.inverse().apply_coords(np.array([[2.0, 2.0], [1.0, 0.5]]))
    return [list(inp.image.shape), inp.boxes.tolist(), back.tolist()]
