import pytest
import torch

from detectron2.modeling import GeneralizedRCNN, RetinaNet
from detectron2.utils.testing import get_model_no_weights, random_boxes


def test_random_boxes_shape_dtype_and_device() -> None:
    boxes = random_boxes(7, 50, device="cpu")
    assert isinstance(boxes, torch.Tensor)
    assert tuple(boxes.shape) == (7, 4)
    assert boxes.dtype == torch.float32
    assert boxes.device.type == "cpu"


def test_random_boxes_zero_and_one_box() -> None:
    empty = random_boxes(0, device="cpu")
    assert tuple(empty.shape) == (0, 4)
    assert empty.dtype == torch.float32
    assert tuple(random_boxes(1, device="cpu").shape) == (1, 4)


def test_random_boxes_values_for_seed_zero() -> None:
    torch.manual_seed(0)
    boxes = random_boxes(2, 100, device="cpu")
    expected = torch.tensor(
        [
            [24.812830, 38.411091, 29.236702, 45.012615],
            [15.371140, 31.703934, 39.875813, 76.526169],
        ]
    )
    assert tuple(boxes.shape) == (2, 4)
    assert torch.allclose(boxes, expected, rtol=1e-5, atol=1e-4)


def test_random_boxes_clamps_small_coordinates_to_one() -> None:
    torch.manual_seed(0)
    boxes = random_boxes(4, 10, device="cpu")
    expected = torch.tensor(
        [
            [2.481283, 3.841109, 3.481283, 4.841109],
            [1.537114, 3.170393, 3.987581, 7.652617],
            [2.278140, 3.161531, 4.022607, 5.170118],
            [1.000000, 1.000000, 2.469442, 3.592609],
        ]
    )
    assert tuple(boxes.shape) == (4, 4)
    assert torch.allclose(boxes, expected, rtol=1e-5, atol=1e-5)
    # the last box had corner coordinates below 1 before clamping
    assert boxes[3, :2].tolist() == [1.0, 1.0]


@pytest.mark.parametrize("max_coord", [1, 2])
def test_random_boxes_tiny_max_coord_gives_unit_boxes(max_coord: int) -> None:
    # every drawn coordinate is below 1, so all of them are clamped to 1
    boxes = random_boxes(3, max_coord, device="cpu")
    assert boxes.tolist() == [[1.0, 1.0, 2.0, 2.0]] * 3


@pytest.mark.parametrize("max_coord", [4, 100, 1000])
def test_random_boxes_coordinate_ranges(max_coord: int) -> None:
    torch.manual_seed(3)
    boxes = random_boxes(300, max_coord, device="cpu")
    half = max_coord * 0.5
    assert tuple(boxes.shape) == (300, 4)
    # the top-left corner is in [1, max_coord / 2]
    assert bool((boxes[:, :2] >= 1.0).all())
    assert bool((boxes[:, :2] <= half).all())
    # width and height are in [1, max_coord / 2] as well
    sizes = boxes[:, 2:] - boxes[:, :2]
    assert bool((sizes >= 1.0 - 1e-4).all())
    assert bool((sizes <= half + 1e-3).all())
    # so that no coordinate exceeds max_coord
    assert bool((boxes <= max_coord).all())
    # and the samples do spread over the range instead of collapsing
    assert float(boxes[:, :2].max()) > 0.9 * half
    assert float(boxes[:, 2:].max()) > 0.8 * max_coord


def test_random_boxes_default_max_coord_is_100() -> None:
    torch.manual_seed(11)
    default = random_boxes(5)
    torch.manual_seed(11)
    explicit = random_boxes(5, 100, device="cpu")
    assert tuple(default.shape) == (5, 4)
    assert default.device.type == "cpu"
    assert torch.equal(default, explicit)


def test_random_boxes_successive_calls_and_reseeding() -> None:
    torch.manual_seed(5)
    first = random_boxes(3, 100, device="cpu")
    second = random_boxes(3, 100, device="cpu")
    # the second call continues the random stream
    assert not torch.equal(first, second)
    torch.manual_seed(5)
    again = random_boxes(3, 100, device="cpu")
    assert torch.equal(first, again)
    assert torch.equal(second, random_boxes(3, 100, device="cpu"))


def test_get_model_no_weights_from_yaml_config() -> None:
    model = get_model_no_weights("Misc/scratch_mask_rcnn_R_50_FPN_3x_gn.yaml")
    assert isinstance(model, torch.nn.Module)
    assert isinstance(model, GeneralizedRCNN)
    assert not isinstance(model, RetinaNet)
    assert len(list(model.parameters())) > 0


def test_get_model_no_weights_from_lazy_config() -> None:
    model = get_model_no_weights("common/models/retinanet.py")
    assert isinstance(model, torch.nn.Module)
    assert isinstance(model, RetinaNet)
    assert len(list(model.parameters())) > 0


def test_get_model_no_weights_unknown_config() -> None:
    with pytest.raises(RuntimeError) as excinfo:
        get_model_no_weights("Invalid/config.yaml")
    assert str(excinfo.value) == "Invalid/config.yaml not available in Model Zoo!"
