import torch
from torch import nn

from detectron2.modeling import Backbone, GeneralizedRCNN, ProposalNetwork, detector_postprocess
from detectron2.structures import Boxes, Instances


class PlainBackbone(Backbone):
    def forward(self, x):
        return {"feat": x}


class HalfImageProposals(nn.Module):
    def forward(self, images, features, gt_instances=None):
        proposals = [
            Instances(
                (h, w),
                proposal_boxes=Boxes(torch.tensor([[0.0, 0.0, w / 2, float(h)]])),
                objectness_logits=torch.tensor([1.0]),
            )
            for h, w in images.image_sizes
        ]
        return proposals, {"loss_rpn": torch.tensor(0.5)}


def rounded(tensor):
    return [[round(float(v), 3) for v in row] for row in tensor]


def show(instances):
    fields = instances.get_fields()
    boxes = fields.get("pred_boxes", fields.get("proposal_boxes"))
    return {
        "size": [int(s) for s in instances.image_size],
        "fields": sorted(fields),
        "boxes": rounded(boxes.tensor),
    }


def scenario_postprocess_upscale_by_three_and_two():
    inst = Instances((10, 20), pred_boxes=Boxes(torch.tensor([[1.0, 2.0, 5.0, 6.0]])))
    return show(detector_postprocess(inst, 20, 60))


def scenario_postprocess_box_touching_image_border_only():
    inst = Instances((10, 20), pred_boxes=Boxes(torch.tensor([[20.0, 0.0, 25.0, 5.0]])))
    return show(detector_postprocess(inst, 10, 20))


def scenario_postprocess_negative_coordinates():
    inst = Instances((10, 20), pred_boxes=Boxes(torch.tensor([[-4.0, -2.0, 6.0, 3.0]])))
    return show(detector_postprocess(inst, 5, 10))


def scenario_postprocess_degenerate_box_of_zero_width():
    inst = Instances(
        (10, 20),
        pred_boxes=Boxes(torch.tensor([[3.0, 1.0, 3.0, 4.0], [3.0, 1.0, 4.0, 4.0]])),
        scores=torch.tensor([0.5, 0.25]),
    )
    out = detector_postprocess(inst, 10, 20)
    return [show(out), out.scores.tolist()]


def scenario_postprocess_called_twice_on_its_own_output():
    inst = Instances((10, 20), pred_boxes=Boxes(torch.tensor([[1.0, 2.0, 5.0, 6.0]])))
    once = detector_postprocess(inst, 20, 40)
    twice = detector_postprocess(once, 40, 80)
    return show(twice)


def scenario_postprocess_half_mask_into_larger_image():
    mask = torch.zeros(1, 1, 4, 4)
    mask[0, 0, :, :2] = 1.0
    inst = Instances(
        (4, 4), pred_boxes=Boxes(torch.tensor([[0.0, 0.0, 4.0, 4.0]])), pred_masks=mask
    )
    out = detector_postprocess(inst, 8, 8)
    return [list(out.pred_masks.shape), out.pred_masks[0].int().tolist()]


def scenario_postprocess_keypoints_without_instances():
    inst = Instances(
        (4, 4), pred_boxes=Boxes(torch.zeros(0, 4)), pred_keypoints=torch.zeros(0, 17, 3)
    )
    out = detector_postprocess(inst, 8, 8)
    return [show(out), list(out.pred_keypoints.shape)]


def scenario_postprocess_only_gt_boxes():
    inst = Instances((4, 4), gt_boxes=Boxes(torch.tensor([[0.0, 0.0, 1.0, 1.0]])))
    return show(detector_postprocess(inst, 8, 8))


def scenario_rcnn_single_channel_mean_broadcast_over_three_channels():
    model = GeneralizedRCNN(
        backbone=PlainBackbone(),
        proposal_generator=None,
        roi_heads=nn.Identity(),
        pixel_mean=[1.0],
        pixel_std=[4.0],
    )
    images = model.preprocess_image([{"image": torch.full((3, 1, 2), 9.0)}])
    return [list(images.tensor.shape), images.tensor.flatten().tolist()]


def scenario_rcnn_preprocess_empty_batch():
    model = GeneralizedRCNN(
        backbone=PlainBackbone(),
        proposal_generator=None,
        roi_heads=nn.Identity(),
        pixel_mean=[1.0],
        pixel_std=[4.0],
    )
    return model.preprocess_image([])


def scenario_rcnn_vis_period_without_input_format():
    return GeneralizedRCNN(
        backbone=PlainBackbone(),
        proposal_generator=None,
        roi_heads=nn.Identity(),
        pixel_mean=[1.0],
        pixel_std=[4.0],
        vis_period=3,
    )


def scenario_proposal_network_eval_with_only_height_given():
    model = ProposalNetwork(
        backbone=PlainBackbone(),
        proposal_generator=HalfImageProposals(),
        pixel_mean=[0.0],
        pixel_std=[1.0],
    )
    model.eval()
    out = model([{"image": torch.zeros(1, 4, 6), "height": 8}])
    return show(out[0]["proposals"])


def scenario_proposal_network_training_then_eval():
    model = ProposalNetwork(
        backbone=PlainBackbone(),
        proposal_generator=HalfImageProposals(),
        pixel_mean=[0.0],
        pixel_std=[1.0],
    )
    losses = model([{"image": torch.zeros(1, 4, 6)}])
    model.eval()
    out = model([{"image": torch.zeros(1, 4, 6), "width": 3}])
    return [{k: float(v) for k, v in losses.items()}, show(out[0]["proposals"])]
