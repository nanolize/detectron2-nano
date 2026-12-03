import numpy as np
import torch

from detectron2.structures import (
    Boxes,
    BoxMode,
    pairwise_ioa,
    pairwise_iou,
    pairwise_point_box_distance,
)


def rounded(tensor, digits=4):
    values = tensor.tolist()
    if isinstance(values, list):
        return [rounded(torch.as_tensor(v), digits) for v in values]
    if isinstance(values, bool):
        return values
    return round(float(values), digits)


def scenario_same_mode_conversion_for_each_boxmode():
    return [[m.name, int(m), BoxMode.convert([1, 2, 3, 4], m, m)] for m in BoxMode]


def scenario_convert_float_list_xyxy_to_xywh():
    return BoxMode.convert([1.5, 2.5, 4.0, 10.0], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)


def scenario_convert_int_tuple_xywh_to_xyxy():
    return BoxMode.convert((1, 2, 3, 4), BoxMode.XYWH_ABS, BoxMode.XYXY_ABS)


def scenario_convert_negative_size_xywh_to_xyxy():
    return BoxMode.convert([5.0, 5.0, -2.0, -3.0], BoxMode.XYWH_ABS, BoxMode.XYXY_ABS)


def scenario_convert_rotated_30_degrees_to_xyxy():
    out = BoxMode.convert([0.0, 0.0, 4.0, 2.0, 30.0], BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS)
    return [round(v, 5) for v in out]


def scenario_convert_rotated_int_tuple_to_xyxy():
    return BoxMode.convert((50, 50, 30, 20, 0), BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS)


def scenario_convert_xywh_float_list_to_xywha():
    return BoxMode.convert([1.0, 2.0, 3.0, 5.0], BoxMode.XYWH_ABS, BoxMode.XYWHA_ABS)


def scenario_convert_xywh_int_list_with_odd_size_to_xywha():
    return BoxMode.convert([1, 2, 3, 5], BoxMode.XYWH_ABS, BoxMode.XYWHA_ABS)


def scenario_convert_int_array_xyxy_to_xywh():
    box = np.asarray([[5, 5, 10, 10], [1, 1, 2, 3]], dtype=np.int32)
    out = BoxMode.convert(box, BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)
    return [str(out.dtype), out.tolist(), box.tolist()]


def scenario_convert_float64_tensor_xywh_to_xywha():
    box = torch.tensor([[30, 40, 70, 60], [-1, -1, 2, 2]], dtype=torch.float64)
    out = BoxMode.convert(box, BoxMode.XYWH_ABS, BoxMode.XYWHA_ABS)
    return [str(out.dtype), out.tolist(), box.tolist()]


def scenario_convert_same_mode_with_three_values():
    return BoxMode.convert([1, 2, 3], BoxMode.XYWH_ABS, BoxMode.XYWH_ABS)


def scenario_convert_same_relative_mode():
    return BoxMode.convert((0.1, 0.2, 0.3, 0.4), BoxMode.XYWH_REL, BoxMode.XYWH_REL)


def scenario_convert_list_of_three_values():
    return BoxMode.convert([1, 2, 3], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)


def scenario_convert_nested_list():
    return BoxMode.convert([[1, 2, 3, 4]], BoxMode.XYXY_ABS, BoxMode.XYWH_ABS)


def scenario_convert_from_relative_mode():
    return BoxMode.convert([0.1, 0.2, 0.3, 0.4], BoxMode.XYXY_REL, BoxMode.XYXY_ABS)


def scenario_convert_to_relative_mode():
    return BoxMode.convert([1, 2, 3, 4], BoxMode.XYWH_ABS, BoxMode.XYWH_REL)


def scenario_convert_xyxy_to_xywha():
    return BoxMode.convert([1, 2, 3, 4], BoxMode.XYXY_ABS, BoxMode.XYWHA_ABS)


def scenario_convert_xywha_to_xywh():
    return BoxMode.convert([1, 2, 3, 4, 0], BoxMode.XYWHA_ABS, BoxMode.XYWH_ABS)


def scenario_convert_four_values_from_xywha():
    return BoxMode.convert([50, 50, 30, 20], BoxMode.XYWHA_ABS, BoxMode.XYXY_ABS)


def scenario_boxes_repr_two_boxes():
    return repr(Boxes([[0, 0, 1, 1], [2.5, 2, 4, 5]]))


def scenario_boxes_repr_no_boxes():
    return repr(Boxes([]))


def scenario_boxes_str_one_box():
    return str(Boxes(torch.tensor([[10, 20, 30, 40]])))


def scenario_boxes_from_int_tensor():
    b = Boxes(torch.tensor([[1, 2, 3, 4]], dtype=torch.int64))
    return [str(b.tensor.dtype), b.tensor.tolist(), str(b.device)]


def scenario_boxes_from_five_columns():
    return len(Boxes(torch.zeros(2, 5)))


def scenario_boxes_from_flat_list_of_four():
    return len(Boxes([1.0, 2.0, 3.0, 4.0]))


def scenario_boxes_from_empty_tensor():
    b = Boxes(torch.empty(0))
    return [list(b.tensor.shape), len(b), b.area().tolist(), b.nonempty().tolist()]


def scenario_boxes_area_with_flipped_corners():
    return Boxes([[0, 0, 2, 3], [2, 0, 0, 3], [2, 3, 0, 0], [1, 1, 1, 9]]).area().tolist()


def scenario_boxes_clip_then_area_and_nonempty():
    b = Boxes([[-5.0, -5.0, 5.0, 5.0], [8.0, 8.0, 30.0, 30.0], [50.0, 50.0, 60.0, 60.0]])
    b.clip((10, 20))
    return [b.tensor.tolist(), b.area().tolist(), b.nonempty().tolist()]


def scenario_boxes_clip_twice_with_shrinking_size():
    b = Boxes([[-5.0, -5.0, 50.0, 50.0], [1.0, 2.0, 3.0, 4.0]])
    b.clip((40, 30))
    first = b.tensor.tolist()
    b.clip((3, 2))
    return [first, b.tensor.tolist()]


def scenario_boxes_clip_with_nan():
    b = Boxes([[0.0, 0.0, float("nan"), 1.0]])
    return b.clip((10, 10))


def scenario_boxes_clip_with_infinity():
    b = Boxes([[0.0, 0.0, float("inf"), 1.0]])
    return b.clip((10, 10))


def scenario_boxes_nonempty_at_thresholds():
    b = Boxes([[0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 2, 0.5], [0, 0, 3, 3]])
    return [b.nonempty(t).tolist() for t in (0.0, 0.5, 1.0, 2.999, 3.0, -1.0)]


def scenario_boxes_inside_box_at_thresholds():
    b = Boxes([[0, 0, 10, 10], [0, 0, 9, 9], [-1, -1, 5, 5], [-2, 0, 12, 5]])
    return [b.inside_box((10, 10), t).tolist() for t in (0, 1, 2, 3)]


def scenario_boxes_inside_box_height_differs_from_width():
    b = Boxes([[0, 0, 15, 5], [0, 0, 5, 15]])
    return [b.inside_box((10, 20)).tolist(), b.inside_box((20, 10)).tolist()]


def scenario_boxes_centers():
    return Boxes([[0, 0, 1, 3], [-4, -2, 4, 2], [5, 5, 5, 5]]).get_centers().tolist()


def scenario_boxes_scale_twice():
    b = Boxes([[1.0, 2.0, 3.0, 4.0]])
    b.scale(2.0, 0.5)
    first = b.tensor.tolist()
    b.scale(-1.0, 4.0)
    return [first, b.tensor.tolist(), b.area().tolist()]


def scenario_boxes_index_negative_int():
    b = Boxes([[0, 0, 1, 1], [2, 2, 4, 5], [6, 6, 7, 9]])
    return b[-2].tensor.tolist()


def scenario_boxes_index_with_two_ints():
    b = Boxes([[0, 0, 1, 1], [2, 2, 4, 5]])
    return b[0, 0]


def scenario_boxes_index_with_bool_mask():
    b = Boxes([[0, 0, 1, 1], [2, 2, 4, 5], [6, 6, 7, 9]])
    picked = b[torch.tensor([True, False, True])]
    return [type(picked).__name__, picked.tensor.tolist()]


def scenario_boxes_index_with_slice_step_two():
    b = Boxes([[0, 0, 1, 1], [2, 2, 4, 5], [6, 6, 7, 9]])
    return b[::2].tensor.tolist()


def scenario_boxes_cat_empty_list():
    x = Boxes.cat([])
    return [type(x).__name__, list(x.tensor.shape), len(x)]


def scenario_boxes_cat_then_scale_leaves_inputs():
    a = Boxes([[1.0, 1.0, 2.0, 2.0]])
    b = Boxes([[3.0, 3.0, 4.0, 4.0]])
    x = Boxes.cat([a, b, a])
    x.scale(2.0, 3.0)
    return [x.tensor.tolist(), a.tensor.tolist(), b.tensor.tolist()]


def scenario_boxes_cat_given_a_tensor_in_the_list():
    return len(Boxes.cat([Boxes([[0, 0, 1, 1]]), torch.zeros(1, 4)]))


def scenario_boxes_cat_given_boxes_instead_of_list():
    return len(Boxes.cat(Boxes([[0, 0, 1, 1]])))


def scenario_boxes_clone_then_clip_original():
    b = Boxes([[-1.0, -1.0, 8.0, 8.0]])
    c = b.clone()
    b.clip((4, 4))
    return [b.tensor.tolist(), c.tensor.tolist(), type(c).__name__]


def scenario_boxes_to_cpu_by_name():
    b = Boxes([[0, 0, 1, 1]]).to("cpu")
    return [type(b).__name__, str(b.device), b.tensor.tolist()]


def scenario_boxes_iteration_rows():
    return [row.tolist() for row in Boxes([[0, 0, 1, 1], [2, 2, 4, 5]])]


def scenario_iou_matrix_partial_overlaps():
    a = Boxes([[0.0, 0.0, 4.0, 4.0], [10.0, 10.0, 12.0, 14.0]])
    b = Boxes([[2.0, 2.0, 6.0, 6.0], [0.0, 0.0, 4.0, 4.0], [11.0, 12.0, 20.0, 20.0]])
    return rounded(pairwise_iou(a, b))


def scenario_iou_of_zero_area_boxes():
    a = Boxes([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 5.0]])
    return pairwise_iou(a, a).tolist()


def scenario_iou_with_flipped_box():
    a = Boxes([[0.0, 0.0, 4.0, 4.0]])
    b = Boxes([[3.0, 3.0, 1.0, 1.0], [1.0, 1.0, 3.0, 3.0]])
    return rounded(pairwise_iou(a, b))


def scenario_iou_shapes_with_no_boxes():
    some = Boxes([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 2.0, 2.0]])
    none = Boxes([])
    return [
        list(pairwise_iou(none, some).shape),
        list(pairwise_iou(some, none).shape),
        list(pairwise_ioa(none, some).shape),
        list(pairwise_ioa(some, none).shape),
    ]


def scenario_ioa_in_both_directions():
    big = Boxes([[0.0, 0.0, 4.0, 4.0]])
    small = Boxes([[1.0, 1.0, 2.0, 3.0], [3.0, 3.0, 5.0, 5.0], [8.0, 8.0, 9.0, 9.0]])
    return [rounded(pairwise_ioa(big, small)), rounded(pairwise_ioa(small, big))]


def scenario_ioa_against_zero_area_box():
    a = Boxes([[0.0, 0.0, 4.0, 4.0]])
    b = Boxes([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 4.0, 4.0]])
    return pairwise_ioa(a, b).tolist()


def scenario_point_distances_inside_edge_and_outside():
    points = torch.tensor([[1.0, 2.0], [4.0, 4.0], [-1.0, 9.0]])
    boxes = Boxes([[0.0, 0.0, 4.0, 4.0], [1.0, 2.0, 3.0, 8.0]])
    return pairwise_point_box_distance(points, boxes).tolist()


def scenario_point_distances_with_no_points():
    boxes = Boxes([[0.0, 0.0, 4.0, 4.0]])
    return list(pairwise_point_box_distance(torch.zeros(0, 2), boxes).shape)
