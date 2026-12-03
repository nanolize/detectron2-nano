import pytest
import torch
from torch import Tensor

from detectron2.export.torchscript_patch import patch_instances
from detectron2.structures import Boxes, Instances, ROIMasks
from detectron2.utils.testing import assert_instances_allclose, convert_scripted_instances


def make_instances(**fields: object) -> Instances:
    return Instances((10, 10), **fields)


def failure_text(*args: object, **kwargs: object) -> str:
    with pytest.raises(AssertionError) as excinfo:
        assert_instances_allclose(*args, **kwargs)
    return str(excinfo.value)


def test_convert_scripted_instances_skips_unset_fields() -> None:
    boxes = Boxes(torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]))
    orig = Instances((30, 40), proposal_boxes=boxes)
    with patch_instances({"proposal_boxes": Boxes, "a": Tensor}) as NewInstances:
        scripted = NewInstances.from_instances(orig)
        converted = convert_scripted_instances(scripted)
    assert isinstance(converted, Instances)
    assert converted.image_size == (30, 40)
    # the field "a" was never set on the scripted object and is left out
    assert sorted(converted.get_fields().keys()) == ["proposal_boxes"]
    assert not converted.has("a")
    assert isinstance(converted.proposal_boxes, Boxes)
    assert converted.proposal_boxes.tensor.tolist() == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    assert len(converted) == 2


def test_convert_scripted_instances_output_of_scripted_function() -> None:
    def build(x: Tensor):
        return Instances((3, 4), a=x)

    with patch_instances({"proposal_boxes": Boxes, "a": Tensor}):
        scripted_build = torch.jit.script(build)
        out = scripted_build(torch.arange(6.0).reshape(2, 3))
        assert not isinstance(out, Instances)
        converted = convert_scripted_instances(out)
    assert isinstance(converted, Instances)
    assert converted.image_size == (3, 4)
    assert sorted(converted.get_fields().keys()) == ["a"]
    assert converted.a.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]


def test_convert_scripted_instances_without_any_field() -> None:
    with patch_instances({"a": Tensor}) as NewInstances:
        converted = convert_scripted_instances(NewInstances((7, 9)))
    assert isinstance(converted, Instances)
    assert converted.image_size == (7, 9)
    assert converted.get_fields() == {}


@pytest.mark.parametrize(
    "value, type_text", [(5, "<class 'int'>"), ("x", "<class 'str'>"), (None, "<class 'NoneType'>")]
)
def test_convert_scripted_instances_rejects_other_objects(value: object, type_text: str) -> None:
    with pytest.raises(AssertionError) as excinfo:
        convert_scripted_instances(value)
    assert str(excinfo.value) == f"Expect an Instances object, but got {type_text}!"


def test_allclose_identical_instances_pass() -> None:
    a = make_instances(
        pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 5.0, 5.0]])),
        scores=torch.tensor([0.5]),
        pred_classes=torch.tensor([3]),
    )
    b = make_instances(
        pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 5.0, 5.0]])),
        scores=torch.tensor([0.5]),
        pred_classes=torch.tensor([3]),
    )
    assert assert_instances_allclose(a, b) is None
    assert assert_instances_allclose(a, a) is None


def test_allclose_instances_without_fields_pass() -> None:
    assert assert_instances_allclose(Instances((10, 10)), Instances((10, 10))) is None


def test_allclose_image_size_mismatch_message() -> None:
    a, b = Instances((10, 10)), Instances((10, 11))
    expected = "Two Instances are different! image_size is (10, 10) vs. (10, 11)!"
    assert failure_text(a, b) == expected
    assert failure_text(a, b, size_as_tensor=True) == expected


def test_allclose_custom_message_is_stripped_on_the_right() -> None:
    a, b = Instances((10, 10)), Instances((10, 11))
    assert failure_text(a, b, msg="ctx:   ") == "ctx: image_size is (10, 10) vs. (10, 11)!"
    assert failure_text(a, b, msg="ctx") == "ctx image_size is (10, 10) vs. (10, 11)!"


def test_allclose_size_as_tensor_compares_sizes_by_value() -> None:
    as_list, as_tuple = Instances([10, 10]), Instances((10, 10))
    # compared as they are, a list and a tuple differ
    text = failure_text(as_list, as_tuple)
    assert text == "Two Instances are different! image_size is [10, 10] vs. (10, 10)!"
    # compared as tensors they are equal
    assert assert_instances_allclose(as_list, as_tuple, size_as_tensor=True) is None
    assert assert_instances_allclose(as_tuple, Instances((10, 10)), size_as_tensor=True) is None


def test_allclose_field_names_mismatch_message() -> None:
    a = make_instances(a=torch.tensor([1]))
    b = make_instances(b=torch.tensor([1]), a=torch.tensor([1]))
    assert failure_text(a, b) == "Two Instances are different! Fields are ['a'] vs ['a', 'b']!"
    assert failure_text(b, a, msg="m") == "m Fields are ['a', 'b'] vs ['a']!"


def test_allclose_integer_field_must_be_equal() -> None:
    a = make_instances(pred_classes=torch.tensor([1, 2]))
    assert assert_instances_allclose(a, make_instances(pred_classes=torch.tensor([1, 2]))) is None
    text = failure_text(a, make_instances(pred_classes=torch.tensor([1, 3])))
    assert text == "Two Instances are different! Field pred_classes is different!"
    # a large rtol does not make integers close
    text = failure_text(a, make_instances(pred_classes=torch.tensor([1, 3])), rtol=10.0)
    assert text == "Two Instances are different! Field pred_classes is different!"


def test_allclose_bool_field_must_be_equal() -> None:
    a = make_instances(keep=torch.tensor([True, False]))
    assert assert_instances_allclose(a, make_instances(keep=torch.tensor([True, False]))) is None
    text = failure_text(a, make_instances(keep=torch.tensor([True, True])))
    assert text == "Two Instances are different! Field keep is different!"


def test_allclose_float_field_tolerance_scales_with_magnitude() -> None:
    # the same absolute difference of 5e-4 ...
    small = make_instances(scores=torch.tensor([1.0, 1.0]))
    small_other = make_instances(scores=torch.tensor([1.0, 1.0005]))
    large = make_instances(scores=torch.tensor([100.0, 1.0]))
    large_other = make_instances(scores=torch.tensor([100.0, 1.0005]))
    # ... is too much when the largest magnitude is 1
    text = failure_text(small, small_other)
    assert text == "Two Instances are different! Field scores differs too much!"
    # ... and is accepted when the largest magnitude is 100
    assert assert_instances_allclose(large, large_other) is None


def test_allclose_float_field_rtol_argument() -> None:
    a = make_instances(scores=torch.tensor([1.0, 1.0]))
    b = make_instances(scores=torch.tensor([1.0, 1.0005]))
    assert assert_instances_allclose(a, b, rtol=1e-3) is None
    text = failure_text(a, b, rtol=1e-4, msg="scores check")
    assert text == "scores check Field scores differs too much!"


def test_allclose_boxes_field_has_larger_tolerance() -> None:
    a = make_instances(pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 5.0, 5.0]])))
    near = make_instances(pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 5.0, 5.0005]])))
    far = make_instances(pred_boxes=Boxes(torch.tensor([[1.0, 1.0, 5.0, 5.01]])))
    # a difference of 5e-4 on a coordinate of 5 passes for boxes
    assert assert_instances_allclose(a, near) is None
    text = failure_text(a, far)
    assert text == "Two Instances are different! Field pred_boxes differs too much!"
    # rtol=1e-3 allows an absolute difference of 0.1 on boxes
    assert assert_instances_allclose(a, far, rtol=1e-3) is None
    assert failure_text(a, near, rtol=1e-7) == text


def test_allclose_roi_masks_field_has_larger_tolerance() -> None:
    a = make_instances(pred_masks=ROIMasks(torch.zeros(1, 2, 2)))
    near = make_instances(pred_masks=ROIMasks(torch.zeros(1, 2, 2) + 0.0005))
    far = make_instances(pred_masks=ROIMasks(torch.zeros(1, 2, 2) + 0.01))
    assert assert_instances_allclose(a, near) is None
    text = failure_text(a, far)
    assert text == "Two Instances are different! Field pred_masks differs too much!"


def test_allclose_reports_first_differing_field_in_sorted_order() -> None:
    a = make_instances(b=torch.tensor([1, 2]), a=torch.tensor([1.0, 2.0]))
    other = make_instances(a=torch.tensor([1.0, 3.0]), b=torch.tensor([1, 5]))
    assert failure_text(a, other) == "Two Instances are different! Field a differs too much!"
    only_b = make_instances(a=torch.tensor([1.0, 2.0]), b=torch.tensor([1, 5]))
    assert failure_text(a, only_b) == "Two Instances are different! Field b is different!"


def test_allclose_unknown_field_type_raises_value_error() -> None:
    a = make_instances(names=["x"])
    b = make_instances(names=["x"])
    with pytest.raises(ValueError) as excinfo:
        assert_instances_allclose(a, b)
    assert str(excinfo.value) == "Don't know how to compare type <class 'list'>"


def test_allclose_options_are_keyword_only() -> None:
    a = make_instances(scores=torch.tensor([1.0]))
    with pytest.raises(TypeError):
        assert_instances_allclose(a, a, 1e-3)


def test_allclose_accepts_scripted_instances_on_either_side() -> None:
    orig = Instances((30, 30), proposal_boxes=Boxes(torch.tensor([[1.0, 2.0, 3.0, 4.0]])))
    moved = Instances((30, 30), proposal_boxes=Boxes(torch.tensor([[1.0, 2.0, 3.0, 9.0]])))
    with patch_instances({"proposal_boxes": Boxes, "a": Tensor}) as NewInstances:
        scripted = NewInstances.from_instances(orig)
        assert assert_instances_allclose(scripted, orig) is None
        assert assert_instances_allclose(orig, scripted) is None
        assert assert_instances_allclose(scripted, scripted) is None
        text = failure_text(scripted, moved)
        assert text == "Two Instances are different! Field proposal_boxes differs too much!"
        assert failure_text(moved, scripted, msg="x") == "x Field proposal_boxes differs too much!"


def test_allclose_rejects_objects_that_are_no_instances() -> None:
    a = Instances((10, 10))
    assert failure_text(5, a) == "Expect an Instances object, but got <class 'int'>!"
    assert failure_text(a, "s") == "Expect an Instances object, but got <class 'str'>!"
