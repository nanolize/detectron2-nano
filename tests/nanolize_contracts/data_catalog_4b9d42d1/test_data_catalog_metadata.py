"""Metadata: attribute access, consistency of repeated assignment, set, get and as_dict."""

import types
import pytest

from detectron2.data import Metadata
from detectron2.data import catalog as catalog_module


def test_metadata_without_arguments_is_named_not_available_and_empty():
    meta = Metadata()
    assert meta.name == "N/A"
    assert meta.as_dict() == {}
    assert meta.get("name") == "N/A"


def test_constructor_keywords_become_attributes():
    meta = Metadata(name="toy", thing_classes=["cat", "dog"], ignore_label=255)
    assert isinstance(meta, types.SimpleNamespace)
    assert meta.name == "toy"
    assert meta.thing_classes == ["cat", "dog"]
    assert meta.ignore_label == 255
    assert meta.as_dict() == {
        "name": "toy",
        "thing_classes": ["cat", "dog"],
        "ignore_label": 255,
    }


def test_both_modules_give_the_same_metadata_class():
    meta = catalog_module.Metadata(name="toy")
    assert isinstance(meta, Metadata)
    assert isinstance(Metadata(name="toy"), catalog_module.Metadata)
    assert meta.set(evaluator_type="coco").as_dict() == {"name": "toy", "evaluator_type": "coco"}
    assert meta == Metadata(name="toy", evaluator_type="coco")


def test_missing_attribute_of_empty_metadata_says_it_is_empty():
    with pytest.raises(AttributeError) as excinfo:
        _ = Metadata(name="toy").thing_classes
    assert str(excinfo.value) == (
        "Attribute 'thing_classes' does not exist in the metadata of dataset 'toy': "
        "metadata is empty."
    )

    with pytest.raises(AttributeError) as excinfo:
        _ = Metadata().thing_classes
    assert str(excinfo.value) == (
        "Attribute 'thing_classes' does not exist in the metadata of dataset 'N/A': "
        "metadata is empty."
    )


def test_missing_attribute_of_filled_metadata_names_the_available_keys():
    meta = Metadata(name="toy")
    meta.thing_classes = ["cat"]
    meta.json_file = "toy.json"
    with pytest.raises(AttributeError) as excinfo:
        _ = meta.stuff_classes
    assert str(excinfo.value) == (
        "Attribute 'stuff_classes' does not exist in the metadata of dataset 'toy'. "
        "Available keys are dict_keys(['name', 'thing_classes', 'json_file'])."
    )


def test_missing_attribute_counts_as_absent_for_hasattr_and_getattr_default():
    meta = Metadata(name="toy", thing_classes=["cat"])
    assert hasattr(meta, "thing_classes") is True
    assert hasattr(meta, "stuff_classes") is False
    assert getattr(meta, "stuff_classes", "fallback") == "fallback"


def test_attribute_assignment_is_read_back():
    meta = Metadata(name="toy")
    meta.thing_classes = ["cat", "dog"]
    meta.thing_colors = [(0, 0, 0), (255, 255, 255)]
    assert meta.thing_classes == ["cat", "dog"]
    assert meta.thing_colors == [(0, 0, 0), (255, 255, 255)]
    assert meta.as_dict() == {
        "name": "toy",
        "thing_classes": ["cat", "dog"],
        "thing_colors": [(0, 0, 0), (255, 255, 255)],
    }


def test_assigning_an_equal_value_again_is_accepted():
    meta = Metadata(name="toy")
    meta.thing_classes = ["cat", "dog"]
    meta.thing_classes = ["cat", "dog"]
    meta.thing_classes = list(("cat", "dog"))
    assert meta.thing_classes == ["cat", "dog"]
    assert meta.as_dict() == {"name": "toy", "thing_classes": ["cat", "dog"]}


def test_assigning_a_different_value_is_refused_and_keeps_the_first():
    meta = Metadata(name="toy")
    meta.thing_classes = ["cat"]
    with pytest.raises(AssertionError) as excinfo:
        meta.thing_classes = ["dog"]
    assert str(excinfo.value) == (
        "Attribute 'thing_classes' in the metadata of 'toy' cannot be set "
        "to a different value!\n['cat'] != ['dog']"
    )
    assert meta.thing_classes == ["cat"]

    # the refusal does not stop later assignments of equal or new values
    meta.thing_classes = ["cat"]
    meta.stuff_classes = ["sky"]
    assert meta.as_dict() == {"name": "toy", "thing_classes": ["cat"], "stuff_classes": ["sky"]}


def test_value_given_to_the_constructor_cannot_be_changed_either():
    meta = Metadata(name="toy", ignore_label=255)
    with pytest.raises(AssertionError) as excinfo:
        meta.ignore_label = 0
    assert str(excinfo.value) == (
        "Attribute 'ignore_label' in the metadata of 'toy' cannot be set "
        "to a different value!\n255 != 0"
    )
    assert meta.ignore_label == 255


def test_name_cannot_be_changed_but_can_be_set_to_itself():
    meta = Metadata(name="toy")
    meta.name = "toy"
    with pytest.raises(AssertionError) as excinfo:
        meta.name = "other"
    assert str(excinfo.value) == (
        "Attribute 'name' in the metadata of 'toy' cannot be set to a different value!\n"
        "toy != other"
    )
    assert meta.name == "toy"


def test_set_stores_every_keyword_and_can_be_chained():
    meta = Metadata(name="toy")
    returned = meta.set(thing_classes=["cat"], evaluator_type="coco")
    assert returned == meta
    assert meta.thing_classes == ["cat"]
    assert meta.evaluator_type == "coco"

    chained = Metadata(name="toy").set(json_file="a.json").set(image_root="images")
    assert chained.as_dict() == {"name": "toy", "json_file": "a.json", "image_root": "images"}

    # what set returns is the metadata it was called on: a later change shows on it
    returned.image_root = "root"
    assert meta.image_root == "root"


def test_set_without_keywords_changes_nothing():
    meta = Metadata(name="toy", thing_classes=["cat"])
    assert meta.set().as_dict() == {"name": "toy", "thing_classes": ["cat"]}
    assert meta.as_dict() == {"name": "toy", "thing_classes": ["cat"]}


def test_set_with_a_conflicting_value_keeps_the_keywords_before_it():
    meta = Metadata(name="toy", evaluator_type="coco")
    meta.set(evaluator_type="coco")
    with pytest.raises(AssertionError) as excinfo:
        meta.set(json_file="a.json", evaluator_type="lvis", image_root="images")
    assert str(excinfo.value) == (
        "Attribute 'evaluator_type' in the metadata of 'toy' cannot be set "
        "to a different value!\ncoco != lvis"
    )
    assert meta.as_dict() == {"name": "toy", "evaluator_type": "coco", "json_file": "a.json"}


def test_get_returns_the_value_or_the_default():
    meta = Metadata(name="toy", thing_classes=["cat"], ignore_label=0)
    assert meta.get("thing_classes") == ["cat"]
    assert meta.get("ignore_label", 255) == 0
    assert meta.get("name") == "toy"
    assert meta.get("stuff_classes") is None
    assert meta.get("stuff_classes", []) == []
    assert meta.get("stuff_classes", default="none") == "none"

    meta.stuff_classes = ["sky"]
    assert meta.get("stuff_classes", []) == ["sky"]


def test_as_dict_is_a_copy_that_does_not_write_back():
    meta = Metadata(name="toy", thing_classes=["cat"])
    snapshot = meta.as_dict()
    assert isinstance(snapshot, dict)
    snapshot["evaluator_type"] = "coco"
    snapshot["name"] = "changed"
    assert meta.get("evaluator_type") is None
    assert meta.name == "toy"
    assert meta.as_dict() == {"name": "toy", "thing_classes": ["cat"]}

    # nor does a later change of the metadata show in a dict taken before it
    meta.json_file = "a.json"
    assert "json_file" not in snapshot
    assert meta.as_dict() == {"name": "toy", "thing_classes": ["cat"], "json_file": "a.json"}


def test_old_key_reads_the_value_of_the_key_it_was_renamed_to():
    meta = Metadata(name="toy")
    meta.thing_classes = ["cat", "dog"]
    assert meta.class_names == ["cat", "dog"]
    assert meta.as_dict() == {"name": "toy", "thing_classes": ["cat", "dog"]}


def test_old_key_is_stored_under_the_key_it_was_renamed_to():
    meta = Metadata(name="toy")
    meta.stuff_class_names = ["sky"]
    meta.dataset_id_to_contiguous_id = {1: 0, 3: 1}
    assert meta.stuff_classes == ["sky"]
    assert meta.thing_dataset_id_to_contiguous_id == {1: 0, 3: 1}
    assert meta.as_dict() == {
        "name": "toy",
        "stuff_classes": ["sky"],
        "thing_dataset_id_to_contiguous_id": {1: 0, 3: 1},
    }


def test_old_key_of_a_value_that_was_never_set_is_missing():
    meta = Metadata(name="toy")
    assert meta.get("class_names", "missing") == "missing"
    with pytest.raises(AttributeError) as excinfo:
        _ = meta.stuff_class_names
    assert str(excinfo.value) == (
        "Attribute 'stuff_classes' does not exist in the metadata of dataset 'toy': "
        "metadata is empty."
    )


def test_old_key_cannot_change_the_value_of_the_renamed_key():
    meta = Metadata(name="toy", thing_classes=["cat"])
    with pytest.raises(AssertionError) as excinfo:
        meta.set(class_names=["dog"])
    assert str(excinfo.value) == (
        "Attribute 'thing_classes' in the metadata of 'toy' cannot be set "
        "to a different value!\n['cat'] != ['dog']"
    )
    assert meta.as_dict() == {"name": "toy", "thing_classes": ["cat"]}
