# Indexing, concatenation and conversion of Instances.
import pytest
import torch

from detectron2.structures import Boxes, Instances


def make_instances():
    return Instances(
        (20, 30),
        boxes=Boxes(
            torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0], [2.0, 2.0, 5.0, 6.0]])
        ),
        scores=torch.tensor([0.5, 0.25, 0.125]),
        classes=torch.tensor([3, 1, 3]),
    )


def test_int_index_gives_instances_of_length_one():
    inst = make_instances()
    for index, expected in [(0, 0), (1, 1), (2, 2), (-1, 2), (-3, 0)]:
        one = inst[index]
        assert isinstance(one, Instances)
        assert len(one) == 1
        assert one.image_size == (20, 30)
        assert sorted(one.get_fields()) == ["boxes", "classes", "scores"]
        assert one.scores.tolist() == [inst.scores[expected].item()]
        assert one.classes.tolist() == [inst.classes[expected].item()]
        assert one.boxes.tensor.tolist() == [inst.boxes.tensor[expected].tolist()]


def test_int_index_out_of_range_raises_index_error():
    inst = make_instances()
    info = pytest.raises(IndexError, lambda: inst[3])
    assert str(info.value) == "Instances index out of range!"
    info = pytest.raises(IndexError, lambda: inst[-4])
    assert str(info.value) == "Instances index out of range!"
    empty = Instances((2, 2), ids=[])
    info = pytest.raises(IndexError, lambda: empty[0])
    assert str(info.value) == "Instances index out of range!"


def test_slice_index_applies_to_every_field():
    inst = make_instances()
    part = inst[1:]
    assert len(part) == 2
    assert part.image_size == (20, 30)
    assert part.scores.tolist() == [0.25, 0.125]
    assert part.classes.tolist() == [1, 3]
    assert part.boxes.tensor.tolist() == [[1.0, 1.0, 2.0, 2.0], [2.0, 2.0, 5.0, 6.0]]
    step = inst[::2]
    assert step.scores.tolist() == [0.5, 0.125]
    assert step.classes.tolist() == [3, 3]


def test_slice_past_the_end_gives_empty_instances():
    inst = make_instances()
    none = inst[3:]
    assert len(none) == 0
    assert none.scores.tolist() == []
    assert tuple(none.boxes.tensor.shape) == (0, 4)
    assert none.image_size == (20, 30)


def test_boolean_mask_index_selects_instances():
    inst = make_instances()
    picked = inst[inst.classes == 3]
    assert len(picked) == 2
    assert picked.scores.tolist() == [0.5, 0.125]
    assert picked.classes.tolist() == [3, 3]
    assert picked.boxes.tensor.tolist() == [[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 5.0, 6.0]]
    nothing = inst[torch.tensor([False, False, False])]
    assert len(nothing) == 0
    assert tuple(nothing.boxes.tensor.shape) == (0, 4)
    assert nothing.classes.tolist() == []


def test_integer_tensor_index_reorders_and_repeats():
    inst = make_instances()
    picked = inst[torch.tensor([2, 0, 2])]
    assert len(picked) == 3
    assert picked.scores.tolist() == [0.125, 0.5, 0.125]
    assert picked.classes.tolist() == [3, 3, 3]
    assert picked.boxes.tensor.tolist() == [
        [2.0, 2.0, 5.0, 6.0],
        [0.0, 0.0, 1.0, 1.0],
        [2.0, 2.0, 5.0, 6.0],
    ]


def test_indexing_leaves_the_indexed_instances_unchanged():
    inst = make_instances()
    part = inst[0]
    part.extra = [1]
    assert inst.has("extra") is False
    assert len(inst) == 3
    assert inst.scores.tolist() == [0.5, 0.25, 0.125]


def test_list_fields_are_indexed_by_int_and_slice():
    inst = Instances((3, 4), labels=["a", "b", "c"])
    assert inst[1].labels == ["b"]
    assert inst[-1].labels == ["c"]
    assert inst[:2].labels == ["a", "b"]
    assert len(inst[1]) == 1


def test_cat_concatenates_tensor_list_and_boxes_fields():
    first = Instances(
        (8, 9),
        scores=torch.tensor([0.5, 0.25]),
        labels=["a", "b"],
        boxes=Boxes(torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0]])),
    )
    second = Instances(
        (8, 9),
        scores=torch.tensor([0.75]),
        labels=["c"],
        boxes=Boxes(torch.tensor([[3.0, 3.0, 4.0, 5.0]])),
    )
    third = Instances((8, 9), scores=torch.zeros(0), labels=[], boxes=Boxes(torch.zeros(0, 4)))
    out = Instances.cat([first, second, third])
    assert isinstance(out, Instances)
    assert out.image_size == (8, 9)
    assert len(out) == 3
    assert out.scores.tolist() == [0.5, 0.25, 0.75]
    assert out.labels == ["a", "b", "c"]
    assert isinstance(out.boxes, Boxes)
    assert out.boxes.tensor.tolist() == [
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 2.0, 2.0],
        [3.0, 3.0, 4.0, 5.0],
    ]
    assert sorted(out.get_fields()) == ["boxes", "labels", "scores"]
    # the inputs keep their own fields
    assert len(first) == 2
    assert first.labels == ["a", "b"]
    assert len(second) == 1


def test_cat_keeps_trailing_dimensions_of_tensor_fields():
    first = Instances((4, 4), feats=torch.tensor([[1, 2], [3, 4]]))
    second = Instances((4, 4), feats=torch.tensor([[5, 6]]))
    out = Instances.cat([first, second])
    assert out.feats.tolist() == [[1, 2], [3, 4], [5, 6]]
    assert len(out) == 3


def test_cat_of_one_gives_its_fields_and_size():
    only = Instances((8, 9), labels=["a", "b"], scores=torch.tensor([0.5, 0.25]))
    out = Instances.cat([only])
    assert out.image_size == (8, 9)
    assert len(out) == 2
    assert out.labels == ["a", "b"]
    assert out.scores.tolist() == [0.5, 0.25]


def test_cat_rejects_empty_list_other_objects_and_other_image_size():
    with pytest.raises(AssertionError):
        Instances.cat([])
    with pytest.raises(AssertionError):
        Instances.cat([Instances((2, 2), ids=[1]), {"ids": [2]}])
    with pytest.raises(AssertionError):
        Instances.cat([Instances((2, 2), ids=[1]), Instances((2, 3), ids=[2])])


def test_cat_rejects_field_type_without_concatenation():
    first = Instances((2, 2), ids=(1, 2))
    second = Instances((2, 2), ids=(3,))
    with pytest.raises(ValueError) as info:
        Instances.cat([first, second])
    assert str(info.value) == "Unsupported type <class 'tuple'> for concatenation"


def test_to_converts_fields_that_can_and_keeps_the_rest():
    inst = Instances(
        (6, 7),
        scores=torch.tensor([0.5, 0.25], dtype=torch.float32),
        labels=["a", "b"],
    )
    out = inst.to(torch.float64)
    assert isinstance(out, Instances)
    assert out.image_size == (6, 7)
    assert len(out) == 2
    assert out.scores.dtype == torch.float64
    assert out.scores.tolist() == [0.5, 0.25]
    assert out.labels == ["a", "b"]
    assert sorted(out.get_fields()) == ["labels", "scores"]
    # the source is not converted, and a field added to the result is not added to it
    assert inst.scores.dtype == torch.float32
    out.extra = [1, 2]
    assert inst.has("extra") is False


def test_to_passes_keyword_arguments_to_fields():
    inst = Instances((6, 7), classes=torch.tensor([1, 2, 3], dtype=torch.int64))
    out = inst.to(device="cpu", dtype=torch.int32)
    assert out.classes.dtype == torch.int32
    assert out.classes.tolist() == [1, 2, 3]
    assert out.classes.device == torch.device("cpu")


def test_to_cpu_keeps_boxes_and_values():
    inst = make_instances()
    out = inst.to("cpu")
    assert len(out) == 3
    assert out.image_size == (20, 30)
    assert isinstance(out.boxes, Boxes)
    assert out.boxes.tensor.tolist() == inst.boxes.tensor.tolist()
    assert out.boxes.tensor.device == torch.device("cpu")
    assert out.scores.tolist() == [0.5, 0.25, 0.125]
    assert out.classes.tolist() == [3, 1, 3]


def test_to_on_instances_without_fields_gives_instances_without_fields():
    out = Instances((6, 7)).to("cpu")
    assert out.image_size == (6, 7)
    assert out.get_fields() == {}
