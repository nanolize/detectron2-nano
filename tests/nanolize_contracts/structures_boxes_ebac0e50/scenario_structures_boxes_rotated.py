import torch

from detectron2.structures import Boxes, RotatedBoxes, pairwise_iou_rotated
from detectron2.structures.rotated_boxes import pairwise_iou


def rounded(tensor, digits=3):
    values = tensor.tolist()
    if isinstance(values, list):
        return [rounded(torch.as_tensor(v), digits) for v in values]
    if isinstance(values, bool):
        return values
    return round(float(values), digits) + 0.0


def scenario_rotated_repr_two_boxes():
    return repr(RotatedBoxes([[5, 3, 4, 2, 0], [1, 1, 2, 6, -45]]))


def scenario_rotated_repr_no_boxes():
    return repr(RotatedBoxes([]))


def scenario_rotated_from_int_tensor():
    r = RotatedBoxes(torch.tensor([[5, 3, 4, 2, 90]], dtype=torch.int64))
    return [str(r.tensor.dtype), r.tensor.tolist(), str(r.device)]


def scenario_rotated_from_four_columns():
    return len(RotatedBoxes(torch.zeros(2, 4)))


def scenario_rotated_from_flat_list_of_five():
    return len(RotatedBoxes([5.0, 3.0, 4.0, 2.0, 0.0]))


def scenario_rotated_from_empty_tensor():
    r = RotatedBoxes(torch.empty(0))
    return [list(r.tensor.shape), len(r), r.area().tolist(), r.nonempty().tolist()]


def scenario_rotated_is_a_boxes():
    r = RotatedBoxes([[5, 3, 4, 2, 0]])
    return [isinstance(r, Boxes), type(r).__name__, type(r[0]).__name__, type(r.clone()).__name__]


def scenario_rotated_area_with_negative_width():
    return RotatedBoxes([[0, 0, 4, 2, 10], [0, 0, -4, 2, 0], [0, 0, 0, 7, 0]]).area().tolist()


def scenario_rotated_angles_normalized_around_half_turns():
    angles = [179.5, 180.0, 180.5, -179.5, -180.0, -180.5, 359.0, 360.0, 720.0, -720.0, 1000.0]
    r = RotatedBoxes([[0.0, 0.0, 1.0, 1.0, a] for a in angles])
    r.normalize_angles()
    return r.tensor[:, 4].tolist()


def scenario_rotated_angles_normalized_twice():
    r = RotatedBoxes([[1.0, 2.0, 3.0, 4.0, 450.0], [1.0, 2.0, 3.0, 4.0, -270.0]])
    r.normalize_angles()
    first = r.tensor.tolist()
    r.normalize_angles()
    return [first, r.tensor.tolist()]


def scenario_rotated_clip_horizontal_boxes():
    r = RotatedBoxes(
        [
            [-20.0, 30.0, 100.0, 40.0, 0.0],
            [550.0, 480.0, 200.0, 100.0, 0.0],
            [5.0, 5.0, 2.0, 2.0, 0.0],
        ]
    )
    r.clip((500, 600))
    return [r.tensor.tolist(), r.area().tolist()]


def scenario_rotated_clip_at_default_angle_threshold():
    rows = [[50.0, 50.0, 200.0, 200.0, a] for a in (1.0, -1.0, 1.25, 359.0, 362.0, 180.0)]
    r = RotatedBoxes(rows)
    r.clip((100, 100))
    return r.tensor.tolist()


def scenario_rotated_clip_with_zero_angle_threshold():
    rows = [[50.0, 50.0, 200.0, 200.0, a] for a in (0.0, 0.5, 360.0)]
    r = RotatedBoxes(rows)
    r.clip((100, 100), clip_angle_threshold=0.0)
    return r.tensor.tolist()


def scenario_rotated_clip_box_entirely_outside():
    r = RotatedBoxes([[150.0, 150.0, 20.0, 20.0, 0.0], [-50.0, -50.0, 20.0, 20.0, 0.0]])
    r.clip((100, 100))
    return [r.tensor.tolist(), r.nonempty().tolist()]


def scenario_rotated_clip_then_clip_smaller():
    r = RotatedBoxes([[50.0, 50.0, 200.0, 200.0, 0.0]])
    r.clip((100, 80))
    first = r.tensor.tolist()
    r.clip((10, 20))
    return [first, r.tensor.tolist()]


def scenario_rotated_nonempty_at_thresholds():
    r = RotatedBoxes([[0, 0, 1, 1, 0], [0, 0, 0, 1, 30], [9, 9, 2, 0.5, -30], [0, 0, 3, 3, 90]])
    return [r.nonempty(t).tolist() for t in (0.0, 0.5, 1.0, 3.0, -1.0)]


def scenario_rotated_inside_box_at_thresholds():
    r = RotatedBoxes(
        [
            [5.0, 5.0, 4.0, 2.0, 0.0],
            [1.0, 5.0, 2.0, 2.0, 0.0],
            [0.5, 5.0, 2.0, 2.0, 0.0],
            [9.0, 5.0, 2.0, 2.0, 0.0],
            [2.0, 5.0, 2.0, 8.0, 90.0],
            [5.0, 5.0, 8.0, 8.0, 45.0],
        ]
    )
    return [r.inside_box((10, 10), t).tolist() for t in (0, 1, 3)]


def scenario_rotated_centers():
    return RotatedBoxes([[5, 3, 4, 2, 0], [-1.5, 2.5, 4, 2, 77]]).get_centers().tolist()


def scenario_rotated_scale_equal_factors():
    r = RotatedBoxes([[1.0, 2.0, 3.0, 4.0, 30.0], [5.0, 3.0, 4.0, 2.0, -120.0]])
    r.scale(2.0, 2.0)
    return rounded(r.tensor)


def scenario_rotated_scale_unequal_factors():
    r = RotatedBoxes(
        [[1.0, 1.0, 2.0, 4.0, 0.0], [1.0, 1.0, 2.0, 4.0, 90.0], [1.0, 1.0, 2.0, 4.0, 45.0]]
    )
    r.scale(2.0, 3.0)
    return rounded(r.tensor)


def scenario_rotated_scale_twice():
    r = RotatedBoxes([[1.0, 1.0, 2.0, 4.0, 60.0]])
    r.scale(2.0, 1.0)
    first = rounded(r.tensor)
    r.scale(0.5, 1.0)
    return [first, rounded(r.tensor)]


def scenario_rotated_index_with_two_ints():
    r = RotatedBoxes([[5, 3, 4, 2, 0], [1, 1, 2, 6, -45]])
    return r[0, 0]


def scenario_rotated_index_with_bool_mask():
    r = RotatedBoxes([[5, 3, 4, 2, 0], [1, 1, 2, 6, -45], [0, 0, 1, 1, 10]])
    picked = r[torch.tensor([False, True, True])]
    return [type(picked).__name__, picked.tensor.tolist()]


def scenario_rotated_cat_empty_list():
    x = RotatedBoxes.cat([])
    return [type(x).__name__, list(x.tensor.shape), len(x)]


def scenario_rotated_cat_then_clip_leaves_inputs():
    a = RotatedBoxes([[5.0, 3.0, 40.0, 2.0, 0.0]])
    b = RotatedBoxes([[1.0, 1.0, 2.0, 2.0, 30.0]])
    x = RotatedBoxes.cat([a, b])
    x.clip((10, 10))
    return [x.tensor.tolist(), a.tensor.tolist(), b.tensor.tolist()]


def scenario_rotated_cat_given_plain_boxes_in_the_list():
    return len(RotatedBoxes.cat([RotatedBoxes([[5, 3, 4, 2, 0]]), Boxes([[0, 0, 1, 1]])]))


def scenario_rotated_cat_given_rotated_boxes_instead_of_list():
    return len(RotatedBoxes.cat(RotatedBoxes([[5, 3, 4, 2, 0]])))


def scenario_rotated_to_cpu_non_blocking():
    r = RotatedBoxes([[5, 3, 4, 2, 0]]).to("cpu", non_blocking=True)
    return [type(r).__name__, str(r.device), r.tensor.tolist()]


def scenario_rotated_iteration_rows():
    return [row.tolist() for row in RotatedBoxes([[5, 3, 4, 2, 0], [1, 1, 2, 6, -45]])]


def scenario_rotated_iou_same_box_at_quarter_turns():
    base = RotatedBoxes([[5.0, 3.0, 4.0, 2.0, 90.0]])
    others = RotatedBoxes([[5.0, 3.0, 4.0, 2.0, a] for a in (90.0, -90.0, 270.0, 0.0, 180.0)])
    return rounded(pairwise_iou(base, others))


def scenario_rotated_iou_mixed_angles():
    boxes1 = RotatedBoxes([[5.0, 3.0, 4.0, 2.0, 30.0], [1.0, 1.0, 2.0, 6.0, -45.0]])
    boxes2 = RotatedBoxes(
        [[5.0, 3.0, 4.0, 2.0, 0.0], [2.0, 2.0, 3.0, 3.0, 15.0], [1.0, 1.0, 2.0, 6.0, 135.0]]
    )
    return rounded(pairwise_iou_rotated(boxes1, boxes2))


def scenario_rotated_iou_far_apart_and_zero_area():
    boxes1 = RotatedBoxes([[0.0, 0.0, 2.0, 2.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0]])
    boxes2 = RotatedBoxes([[50.0, 50.0, 2.0, 2.0, 30.0], [1.0, 1.0, 0.0, 0.0, 0.0]])
    return rounded(pairwise_iou(boxes1, boxes2))


def scenario_rotated_iou_shapes_with_no_boxes():
    some = RotatedBoxes([[5.0, 3.0, 4.0, 2.0, 0.0], [1.0, 1.0, 2.0, 2.0, 0.0]])
    none = RotatedBoxes([])
    return [
        list(pairwise_iou(none, some).shape),
        list(pairwise_iou(some, none).shape),
        list(pairwise_iou_rotated(none, none).shape),
    ]
