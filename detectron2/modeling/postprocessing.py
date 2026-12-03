import torch
from torch.nn import functional as F

from detectron2.structures.instances import Instances
from detectron2.structures.masks import ROIMasks


def detector_postprocess(
    results: Instances, output_height: int, output_width: int, mask_threshold: float = 0.5
):
    """
    Rescales detector outputs from results.image_size to the output resolution and drops
    the instances whose box becomes empty. The fields of `results` may change in place.
    """
    in_h, in_w = results.image_size
    if isinstance(output_width, torch.Tensor):
        # sizes may be integer tensors while tracing: divide them as floats
        new_size = torch.stack([output_height, output_width])
        scale_x, scale_y = output_width.float() / in_w, output_height.float() / in_h
    else:
        new_size = (output_height, output_width)
        scale_x, scale_y = output_width / in_w, output_height / in_h
    results = Instances(new_size, **results.get_fields())

    if results.has("pred_boxes"):
        boxes = results.pred_boxes
    elif results.has("proposal_boxes"):
        boxes = results.proposal_boxes
    else:
        boxes = None
    assert boxes is not None, "Predictions must contain boxes!"
    boxes.scale(scale_x, scale_y)
    boxes.clip(results.image_size)
    results = results[boxes.nonempty()]

    if results.has("pred_masks"):
        masks = results.pred_masks
        if not isinstance(masks, ROIMasks):
            masks = ROIMasks(masks[:, 0, :, :])  # from (N, 1, M, M)
        results.pred_masks = masks.to_bitmasks(
            results.pred_boxes, output_height, output_width, mask_threshold
        ).tensor

    if results.has("pred_keypoints"):
        results.pred_keypoints[:, :, 0] *= scale_x
        results.pred_keypoints[:, :, 1] *= scale_y
    return results


def sem_seg_postprocess(result, img_size, output_height, output_width):
    """
    result: (C, H, W) logits of the padded input; img_size: (h, w) of the unpadded input.
    Returns the (C, output_height, output_width) bilinear resampling of the unpadded part.
    """
    cropped = result[:, : img_size[0], : img_size[1]].expand(1, -1, -1, -1)
    return F.interpolate(
        cropped, size=(output_height, output_width), mode="bilinear", align_corners=False
    )[0]
