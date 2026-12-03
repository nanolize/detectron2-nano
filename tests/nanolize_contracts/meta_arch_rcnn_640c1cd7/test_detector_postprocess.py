import pytest
import torch

from detectron2.modeling import detector_postprocess, postprocessing
from detectron2.structures import Boxes, Instances, ROIMasks


def test_boxes_are_scaled_clipped_and_empty_ones_dropped():
    boxes = torch.tensor(
        [
            [1.0, 2.0, 5.0, 6.0],  # inside the image
            [15.0, 4.0, 30.0, 12.0],  # sticks out of the 10x20 image: clipped
            [25.0, 3.0, 30.0, 8.0],  # entirely outside: empty after clipping
            [0.0, 0.0, 20.0, 10.0],  # the whole image
        ]
    )
    results = Instances(
        (10, 20),
        pred_boxes=Boxes(boxes),
        scores=torch.tensor([0.9, 0.8, 0.7, 0.6]),
        pred_classes=torch.tensor([3, 1, 2, 0]),
    )
    out = detector_postprocess(results, 30, 40)

    assert isinstance(out, Instances)
    assert tuple(out.image_size) == (30, 40)
    assert len(out) == 3
    # x is scaled by 40 / 20 = 2 and y by 30 / 10 = 3
    assert out.pred_boxes.tensor.tolist() == [
        [2.0, 6.0, 10.0, 18.0],
        [30.0, 12.0, 40.0, 30.0],
        [0.0, 0.0, 40.0, 30.0],
    ]
    assert out.scores.tolist() == pytest.approx([0.9, 0.8, 0.6])
    assert out.pred_classes.tolist() == [3, 1, 0]
    assert sorted(out.get_fields()) == ["pred_boxes", "pred_classes", "scores"]


def test_same_resolution_keeps_boxes():
    results = Instances((8, 12), pred_boxes=Boxes(torch.tensor([[1.0, 2.0, 3.0, 4.0]])))
    out = postprocessing.detector_postprocess(results, 8, 12)
    assert tuple(out.image_size) == (8, 12)
    assert out.pred_boxes.tensor.tolist() == [[1.0, 2.0, 3.0, 4.0]]


def test_downscaling_gives_fractional_boxes():
    results = Instances(
        (8, 8),
        pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 3.0, 3.0]])),
        scores=torch.tensor([0.5]),
    )
    out = detector_postprocess(results, 4, 16)
    assert tuple(out.image_size) == (4, 16)
    assert out.pred_boxes.tensor.tolist() == [[2.0, 0.5, 6.0, 1.5]]
    assert out.scores.tolist() == [0.5]


def test_proposal_boxes_are_used_without_pred_boxes():
    results = Instances(
        (8, 8),
        proposal_boxes=Boxes(torch.tensor([[1.0, 1.0, 3.0, 3.0], [7.0, 7.0, 9.0, 9.0]])),
        objectness_logits=torch.tensor([1.5, -2.0]),
    )
    out = detector_postprocess(results, 16, 16)
    assert len(out) == 2
    assert out.proposal_boxes.tensor.tolist() == [[2.0, 2.0, 6.0, 6.0], [14.0, 14.0, 16.0, 16.0]]
    assert out.objectness_logits.tolist() == [1.5, -2.0]
    assert not out.has("pred_boxes")


def test_pred_boxes_take_precedence_over_proposal_boxes():
    results = Instances(
        (8, 8),
        pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 3.0, 3.0]])),
        proposal_boxes=Boxes(torch.tensor([[1.0, 1.0, 3.0, 3.0]])),
    )
    out = detector_postprocess(results, 16, 16)
    assert out.pred_boxes.tensor.tolist() == [[2.0, 2.0, 6.0, 6.0]]
    assert out.proposal_boxes.tensor.tolist() == [[1.0, 1.0, 3.0, 3.0]]


def test_instances_without_boxes_are_rejected():
    results = Instances((8, 8), scores=torch.tensor([1.0]))
    with pytest.raises(AssertionError, match="Predictions must contain boxes!"):
        detector_postprocess(results, 4, 4)


def test_no_instances():
    results = Instances((8, 8), pred_boxes=Boxes(torch.zeros(0, 4)), scores=torch.zeros(0))
    out = detector_postprocess(results, 4, 16)
    assert len(out) == 0
    assert tuple(out.image_size) == (4, 16)
    assert tuple(out.pred_boxes.tensor.shape) == (0, 4)
    assert tuple(out.scores.shape) == (0,)


def test_tensor_masks_are_pasted_into_the_output_image():
    results = Instances(
        (8, 8),
        pred_boxes=Boxes(torch.tensor([[2.0, 2.0, 6.0, 6.0]])),
        pred_masks=torch.ones(1, 1, 4, 4),
    )
    out = detector_postprocess(results, 8, 8)
    masks = out.pred_masks
    assert isinstance(masks, torch.Tensor)
    assert masks.dtype == torch.bool
    assert tuple(masks.shape) == (1, 8, 8)
    expected = torch.zeros(8, 8, dtype=torch.bool)
    expected[2:6, 2:6] = True
    assert masks[0].tolist() == expected.tolist()


def test_masks_follow_the_rescaled_boxes():
    results = Instances(
        (8, 8),
        pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 3.0, 3.0]])),
        pred_masks=ROIMasks(torch.ones(1, 4, 4)),
    )
    out = detector_postprocess(results, 16, 16)
    assert out.pred_boxes.tensor.tolist() == [[2.0, 2.0, 6.0, 6.0]]
    assert tuple(out.pred_masks.shape) == (1, 16, 16)
    expected = torch.zeros(16, 16, dtype=torch.bool)
    expected[2:6, 2:6] = True
    assert out.pred_masks[0].tolist() == expected.tolist()


@pytest.mark.parametrize(
    "threshold, expected_pixels",
    [(None, 16), (0.5, 16), (0.59, 16), (0.61, 0), (0.7, 0)],
)
def test_mask_threshold(threshold, expected_pixels):
    results = Instances(
        (8, 8),
        pred_boxes=Boxes(torch.tensor([[2.0, 2.0, 6.0, 6.0]])),
        pred_masks=torch.full((1, 1, 4, 4), 0.6),
    )
    if threshold is None:
        out = detector_postprocess(results, 8, 8)
    else:
        out = detector_postprocess(results, 8, 8, mask_threshold=threshold)
    assert int(out.pred_masks.sum()) == expected_pixels


def test_masks_of_dropped_boxes_are_dropped():
    results = Instances(
        (8, 8),
        pred_boxes=Boxes(torch.tensor([[9.0, 9.0, 12.0, 12.0], [2.0, 2.0, 6.0, 6.0]])),
        pred_masks=torch.ones(2, 1, 4, 4),
    )
    out = detector_postprocess(results, 8, 8)
    assert len(out) == 1
    assert tuple(out.pred_masks.shape) == (1, 8, 8)
    assert int(out.pred_masks.sum()) == 16


def test_keypoints_are_scaled_and_scores_kept():
    results = Instances(
        (8, 8),
        pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 3.0, 3.0]])),
        pred_keypoints=torch.tensor([[[1.0, 2.0, 0.5], [3.0, 4.0, 0.25]]]),
    )
    out = detector_postprocess(results, 16, 24)
    # x is scaled by 24 / 8 = 3 and y by 16 / 8 = 2; the third column is left alone
    assert out.pred_keypoints.tolist() == [[[3.0, 4.0, 0.5], [9.0, 8.0, 0.25]]]
    assert out.pred_boxes.tensor.tolist() == [[3.0, 2.0, 9.0, 6.0]]


def test_tensor_output_size():
    results = Instances((8, 8), pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 3.0, 3.0]])))
    out = detector_postprocess(results, torch.tensor(4), torch.tensor(16))
    assert [int(s) for s in out.image_size] == [4, 16]
    assert out.pred_boxes.tensor.tolist() == [[2.0, 0.5, 6.0, 1.5]]
