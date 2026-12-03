# Inputs for the detection operators on the CPU; the harness records what each one shows.
import torch

from detectron2.layers import (
    DeformConv,
    ModulatedDeformConv,
    ROIAlign,
    ROIAlignRotated,
    batched_nms,
    batched_nms_rotated,
    nms_rotated,
    paste_masks_in_image,
)
from detectron2.layers.rotated_boxes import pairwise_iou_rotated

T = torch.tensor


def image():
    return torch.arange(36, dtype=torch.float32).reshape(1, 1, 6, 6)


def rounded(tensor, digits=3):
    return [round(float(v), digits) for v in tensor.detach().flatten().tolist()]


def scenario_roi_align_3x3_output_of_box_1_1_5_4():
    out = ROIAlign((3, 3), 1.0, 2)(image(), T([[0, 1.0, 1, 5, 4]]))
    return [list(out.shape), rounded(out)]


def scenario_roi_align_legacy_alignment_of_box_1_1_5_4():
    out = ROIAlign((3, 3), 1.0, 2, aligned=False)(image(), T([[0, 1.0, 1, 5, 4]]))
    return [list(out.shape), rounded(out)]


def scenario_roi_align_scale_one_quarter_dense_sampling():
    out = ROIAlign((2, 2), 0.25, 0)(image(), T([[0, 4.0, 4, 20, 16]]))
    return [list(out.shape), rounded(out)]


def scenario_roi_align_rois_with_four_columns():
    return ROIAlign((2, 2), 1.0, 0)(image(), T([[1.0, 1, 3, 3]]))


def scenario_roi_align_repr_with_list_output_size():
    return repr(ROIAlign([4, 2], 2, 1, aligned=False))


def scenario_roi_align_rotated_30_degrees():
    out = ROIAlignRotated((2, 3), 1.0, 2)(image(), T([[0, 3.0, 3, 4, 2, 30.0]]))
    return [list(out.shape), rounded(out)]


def scenario_roi_align_rotated_box_partly_outside_the_image():
    out = ROIAlignRotated((2, 2), 1.0, 2)(image(), T([[0, 0.0, 0, 4, 4, 0.0]]))
    return [list(out.shape), rounded(out)]


def scenario_roi_align_rotated_rois_with_five_columns():
    return ROIAlignRotated((2, 2), 1.0, 0)(image(), T([[0, 2.0, 2, 2, 2]]))


def scenario_roi_align_rotated_repr_with_list_output_size():
    return repr(ROIAlignRotated([4, 2], 2, 1))


def scenario_batched_nms_three_classes_six_boxes():
    boxes = T(
        [
            [0.0, 0, 10, 10],
            [1, 1, 11, 11],
            [2, 2, 12, 12],
            [0, 0, 10, 10],
            [50, 50, 60, 60],
            [51, 51, 61, 61],
        ]
    )
    scores = T([0.5, 0.9, 0.3, 0.8, 0.2, 0.7])
    idxs = T([0, 0, 0, 1, 2, 2])
    return [batched_nms(boxes, scores, idxs, thr).tolist() for thr in (0.3, 0.6, 0.9)]


def scenario_batched_nms_boxes_with_five_columns():
    return batched_nms(torch.zeros(2, 5), torch.zeros(2), torch.zeros(2, dtype=torch.int64), 0.5)


def scenario_nms_rotated_tilted_boxes():
    boxes = T(
        [
            [5.0, 5, 10, 4, 0],
            [5, 5, 10, 4, 10],
            [5, 5, 10, 4, 45],
            [5, 5, 10, 4, 90],
            [5, 5, 4, 10, 0],
        ]
    )
    scores = T([0.9, 0.8, 0.7, 0.6, 0.5])
    return [nms_rotated(boxes, scores, thr).tolist() for thr in (0.2, 0.5, 0.8)]


def scenario_batched_nms_rotated_two_classes_tilted_boxes():
    boxes = T(
        [
            [5.0, 5, 10, 4, 0],
            [5, 5, 10, 4, 10],
            [5, 5, 10, 4, 45],
            [5, 5, 10, 4, 90],
            [5, 5, 4, 10, 0],
        ]
    )
    scores = T([0.5, 0.6, 0.7, 0.8, 0.9])
    idxs = T([0, 1, 0, 1, 0])
    return [batched_nms_rotated(boxes, scores, idxs, thr).tolist() for thr in (0.2, 0.5, 0.8)]


def scenario_batched_nms_rotated_boxes_with_four_columns():
    return batched_nms_rotated(
        torch.zeros(2, 4), torch.zeros(2), torch.zeros(2, dtype=torch.int64), 0.5
    )


def scenario_pairwise_iou_rotated_tilted_boxes():
    first = T([[5.0, 5, 10, 4, 0], [5, 5, 10, 4, 30], [0, 0, 2, 2, 0]])
    second = T([[5.0, 5, 10, 4, 10], [5, 5, 4, 10, 0], [1, 1, 2, 2, 0], [5, 5, 10, 4, 180]])
    iou = pairwise_iou_rotated(first, second)
    return [list(iou.shape), rounded(iou)]


def scenario_paste_masks_soft_4x4_mask_into_6x7_image():
    masks = (torch.arange(16, dtype=torch.float32).reshape(1, 4, 4) / 16.0).repeat(2, 1, 1)
    boxes = T([[1.0, 1, 5, 4], [0.5, 2.5, 6.5, 5.5]])
    soft = paste_masks_in_image(masks, boxes, (6, 7), threshold=-1)
    binary = paste_masks_in_image(masks, boxes, (6, 7), threshold=0.4)
    return [str(soft.dtype), list(soft.shape), str(binary.dtype), binary.int().tolist()]


def scenario_paste_masks_not_square():
    return paste_masks_in_image(torch.ones(1, 2, 3), T([[1.0, 1, 3, 3]]), (5, 5))


def scenario_paste_masks_two_masks_one_box():
    return paste_masks_in_image(torch.ones(2, 2, 2), T([[1.0, 1, 3, 3]]), (5, 5))


def scenario_deform_conv_constant_offset_quarter_pixel():
    conv = DeformConv(1, 2, 3, padding=1)
    torch.nn.init.ones_(conv.weight)
    out = conv(image(), torch.full((1, 18, 6, 6), 0.25))
    # every value is a multiple of 1/16: shown in sixteenths
    return [list(out.shape), [int(round(float(v) * 16)) for v in out.detach().flatten().tolist()]]


def scenario_deform_conv_stride_2_kernel_2x3():
    conv = DeformConv(1, 1, (2, 3), stride=2)
    torch.nn.init.ones_(conv.weight)
    out = conv(image(), torch.zeros(1, 12, 3, 2))
    return [list(out.shape), rounded(out)]


def scenario_deform_conv_input_smaller_than_kernel_5():
    conv = DeformConv(1, 1, 5)
    return conv(torch.ones(1, 1, 3, 3), torch.zeros(1, 50, 3, 3))


def scenario_deform_conv_2d_input():
    conv = DeformConv(1, 1, 3)
    return conv(torch.ones(5, 5), torch.zeros(18, 3, 3))


def scenario_deform_conv_out_channels_5_groups_2():
    return DeformConv(4, 5, 3, groups=2)


def scenario_deform_conv_extra_repr_rectangular():
    conv = DeformConv(8, 4, (1, 7), stride=(2, 1), padding=(0, 3), dilation=(1, 2), groups=4)
    return [conv.extra_repr(), list(conv.weight.shape)]


def scenario_modulated_deform_conv_cpu_tensors():
    conv = ModulatedDeformConv(1, 1, 3, padding=1, bias=False)
    return conv(image(), torch.zeros(1, 18, 6, 6), torch.ones(1, 9, 6, 6))


def scenario_modulated_deform_conv_extra_repr_rectangular():
    conv = ModulatedDeformConv(8, 4, (1, 7), stride=2, padding=3, dilation=2, groups=4)
    return [conv.extra_repr(), list(conv.weight.shape), conv.bias.tolist()]
