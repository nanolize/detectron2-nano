# Fields of an Instances: construction, set/get/has/remove, attribute access, length, printing.
import pytest
import torch

from detectron2.structures import Boxes, Instances


def test_init_keeps_image_size_and_has_no_fields():
    inst = Instances((480, 640))
    assert inst.image_size == (480, 640)
    assert inst.get_fields() == {}
    assert inst.has("scores") is False


def test_init_kwargs_become_fields():
    scores = torch.tensor([0.5, 0.25, 0.125])
    inst = Instances((3, 4), scores=scores, labels=["a", "b", "c"])
    assert inst.image_size == (3, 4)
    assert len(inst) == 3
    assert inst.has("scores") is True
    assert inst.has("labels") is True
    assert inst.has("boxes") is False
    assert torch.equal(inst.get("scores"), scores)
    assert inst.get("labels") == ["a", "b", "c"]
    assert torch.equal(inst.scores, scores)
    assert inst.labels == ["a", "b", "c"]


def test_init_kwargs_of_different_lengths_are_rejected():
    with pytest.raises(AssertionError) as info:
        Instances((3, 4), scores=torch.zeros(3), labels=["a", "b"])
    assert str(info.value) == "Adding a field of length 2 to a Instances of length 3"


def test_attribute_assignment_sets_a_field():
    inst = Instances((10, 20))
    inst.ids = [7, 8]
    inst.classes = torch.tensor([1, 0])
    assert inst.has("ids") is True
    assert inst.get("ids") == [7, 8]
    assert inst.ids == [7, 8]
    assert inst.get("classes").tolist() == [1, 0]
    assert sorted(inst.get_fields()) == ["classes", "ids"]
    assert len(inst) == 2


def test_set_and_attribute_read_agree():
    inst = Instances((10, 20))
    inst.set("ids", [7, 8, 9])
    assert inst.ids == [7, 8, 9]
    assert inst.get("ids") == [7, 8, 9]
    assert len(inst) == 3


def test_get_fields_maps_names_to_data():
    inst = Instances((2, 2), labels=["a", "b"], ids=[1, 2])
    fields = inst.get_fields()
    assert isinstance(fields, dict)
    assert fields == {"labels": ["a", "b"], "ids": [1, 2]}


def test_set_field_of_other_length_is_rejected_and_leaves_fields_unchanged():
    inst = Instances((3, 4), labels=["a", "b"])
    with pytest.raises(AssertionError) as info:
        inst.set("ids", [1])
    assert str(info.value) == "Adding a field of length 1 to a Instances of length 2"
    with pytest.raises(AssertionError) as info:
        inst.ids = [1, 2, 3]
    assert str(info.value) == "Adding a field of length 3 to a Instances of length 2"
    assert inst.has("ids") is False
    assert inst.get_fields() == {"labels": ["a", "b"]}
    assert len(inst) == 2


def test_set_existing_field_replaces_its_value():
    inst = Instances((3, 4), labels=["a", "b"], ids=[1, 2])
    inst.set("labels", ["c", "d"])
    inst.ids = [5, 6]
    assert inst.get_fields() == {"labels": ["c", "d"], "ids": [5, 6]}
    assert len(inst) == 2


def test_only_field_cannot_be_replaced_by_other_length_until_removed():
    inst = Instances((3, 4), labels=["a", "b"])
    with pytest.raises(AssertionError) as info:
        inst.set("labels", ["a", "b", "c"])
    assert str(info.value) == "Adding a field of length 3 to a Instances of length 2"
    assert inst.labels == ["a", "b"]
    inst.remove("labels")
    inst.set("labels", ["a", "b", "c"])
    assert inst.labels == ["a", "b", "c"]
    assert len(inst) == 3


def test_remove_deletes_only_the_named_field():
    inst = Instances((3, 4), labels=["a", "b"], ids=[1, 2])
    assert inst.remove("labels") is None
    assert inst.has("labels") is False
    assert inst.has("ids") is True
    assert inst.get_fields() == {"ids": [1, 2]}
    assert len(inst) == 2
    info = pytest.raises(AttributeError, lambda: inst.labels)
    assert str(info.value) == "Cannot find field 'labels' in the given Instances!"


def test_missing_field_attribute_raises_attribute_error():
    inst = Instances((3, 4), labels=["a", "b"])
    info = pytest.raises(AttributeError, lambda: inst.scores)
    assert str(info.value) == "Cannot find field 'scores' in the given Instances!"
    assert hasattr(inst, "scores") is False
    assert hasattr(inst, "labels") is True


def test_len_is_number_of_instances_of_each_field_kind():
    assert len(Instances((5, 5), scores=torch.zeros(4, 3))) == 4
    assert len(Instances((5, 5), boxes=Boxes(torch.zeros(2, 4)))) == 2
    assert len(Instances((5, 5), ids=[9])) == 1
    assert len(Instances((5, 5), ids=[])) == 0


def test_len_without_fields_raises_before_and_after_fields_existed():
    inst = Instances((5, 5))
    with pytest.raises(NotImplementedError) as info:
        len(inst)
    assert str(info.value) == "Empty Instances does not support __len__!"
    inst.ids = [1, 2]
    assert len(inst) == 2
    inst.remove("ids")
    with pytest.raises(NotImplementedError) as info:
        len(inst)
    assert str(info.value) == "Empty Instances does not support __len__!"


def test_iteration_is_refused():
    inst = Instances((5, 5), ids=[1, 2])
    with pytest.raises(NotImplementedError) as info:
        iter(inst)
    assert str(info.value) == "`Instances` object is not iterable!"
    with pytest.raises(NotImplementedError) as info:
        for _ in inst:
            pass
    assert str(info.value) == "`Instances` object is not iterable!"


def test_str_lists_count_size_and_fields():
    inst = Instances((3, 4), labels=["a", "b"], ids=[1, 2])
    assert str(inst) == (
        "Instances(num_instances=2, image_height=3, image_width=4, "
        "fields=[labels: ['a', 'b'], ids: [1, 2]])"
    )


def test_str_follows_the_fields_after_changes():
    inst = Instances((7, 9), ids=[])
    assert (
        str(inst) == "Instances(num_instances=0, image_height=7, image_width=9, fields=[ids: []])"
    )
    inst.remove("ids")
    inst.ids = [4]
    inst.names = ["x"]
    assert str(inst) == (
        "Instances(num_instances=1, image_height=7, image_width=9, fields=[ids: [4], names: ['x']])"
    )


def test_str_without_fields_raises_like_len():
    with pytest.raises(NotImplementedError) as info:
        str(Instances((3, 4)))
    assert str(info.value) == "Empty Instances does not support __len__!"
