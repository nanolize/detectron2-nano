"""MetadataCatalog: one Metadata for each name, created at the first get."""

import pytest

from detectron2.data import Metadata, MetadataCatalog
from detectron2.data import catalog as catalog_module

ALPHA = "nzc_metadata_catalog_alpha"
BETA = "nzc_metadata_catalog_beta"
PREFIX = "MetadataCatalog(registered metadata: "


@pytest.fixture
def clean_names():
    """Leaves the global catalog without the names these tests create."""
    yield
    for name in (ALPHA, BETA):
        if name in MetadataCatalog:
            MetadataCatalog.pop(name)


def test_first_get_creates_empty_metadata_with_the_name(clean_names):
    assert ALPHA not in MetadataCatalog.list()
    meta = MetadataCatalog.get(ALPHA)
    assert isinstance(meta, Metadata)
    assert meta.name == ALPHA
    assert meta.as_dict() == {"name": ALPHA}
    assert MetadataCatalog.list().count(ALPHA) == 1


def test_later_gets_return_the_metadata_with_what_was_stored(clean_names):
    MetadataCatalog.get(ALPHA).thing_classes = ["person", "dog"]
    assert MetadataCatalog.get(ALPHA).thing_classes == ["person", "dog"]

    MetadataCatalog.get(ALPHA).set(evaluator_type="coco", ignore_label=255)
    assert MetadataCatalog.get(ALPHA).as_dict() == {
        "name": ALPHA,
        "thing_classes": ["person", "dog"],
        "evaluator_type": "coco",
        "ignore_label": 255,
    }

    # a metadata that was fetched earlier shows what later fetches store
    early = MetadataCatalog.get(ALPHA)
    MetadataCatalog.get(ALPHA).json_file = "toy.json"
    assert early.json_file == "toy.json"
    assert MetadataCatalog.list().count(ALPHA) == 1


def test_stored_value_stays_consistent_across_gets(clean_names):
    MetadataCatalog.get(ALPHA).set(thing_classes=["person"])
    MetadataCatalog.get(ALPHA).set(thing_classes=["person"])
    with pytest.raises(AssertionError) as excinfo:
        MetadataCatalog.get(ALPHA).set(thing_classes=["dog"])
    assert str(excinfo.value) == (
        "Attribute 'thing_classes' in the metadata of '{}' cannot be set "
        "to a different value!\n['person'] != ['dog']".format(ALPHA)
    )
    assert MetadataCatalog.get(ALPHA).thing_classes == ["person"]


def test_each_name_has_its_own_metadata(clean_names):
    MetadataCatalog.get(ALPHA).thing_classes = ["person"]
    MetadataCatalog.get(BETA).thing_classes = ["dog"]
    assert MetadataCatalog.get(ALPHA).as_dict() == {"name": ALPHA, "thing_classes": ["person"]}
    assert MetadataCatalog.get(BETA).as_dict() == {"name": BETA, "thing_classes": ["dog"]}


def test_missing_attribute_names_the_dataset(clean_names):
    with pytest.raises(AttributeError) as excinfo:
        _ = MetadataCatalog.get(ALPHA).thing_classes
    assert str(excinfo.value) == (
        "Attribute 'thing_classes' does not exist in the metadata of dataset '{}': "
        "metadata is empty.".format(ALPHA)
    )


def test_empty_name_is_refused(clean_names):
    before = MetadataCatalog.list()
    with pytest.raises(AssertionError):
        MetadataCatalog.get("")
    assert MetadataCatalog.list() == before
    assert "" not in MetadataCatalog.list()

    # a name of one character is the shortest that is accepted
    assert "z" not in before
    try:
        assert MetadataCatalog.get("z").as_dict() == {"name": "z"}
        assert MetadataCatalog.list() == before + ["z"]
    finally:
        MetadataCatalog.pop("z", None)


def test_list_grows_in_the_order_of_the_first_gets(clean_names):
    before = MetadataCatalog.list()
    assert isinstance(before, list)
    MetadataCatalog.get(BETA)
    MetadataCatalog.get(ALPHA)
    MetadataCatalog.get(BETA)
    assert MetadataCatalog.list() == before + [BETA, ALPHA]

    names = MetadataCatalog.list()
    names.clear()
    assert MetadataCatalog.list() == before + [BETA, ALPHA]


def test_remove_forgets_the_metadata_and_the_next_get_starts_empty(clean_names):
    old = MetadataCatalog.get(ALPHA).set(thing_classes=["person"])
    MetadataCatalog.get(BETA).set(thing_classes=["dog"])

    assert MetadataCatalog.remove(ALPHA) is None
    assert ALPHA not in MetadataCatalog.list()
    assert BETA in MetadataCatalog.list()

    fresh = MetadataCatalog.get(ALPHA)
    assert fresh.as_dict() == {"name": ALPHA}
    fresh.thing_classes = ["cat"]
    assert MetadataCatalog.get(ALPHA).thing_classes == ["cat"]
    # the metadata that was removed keeps what it held
    assert old.as_dict() == {"name": ALPHA, "thing_classes": ["person"]}
    assert MetadataCatalog.get(BETA).thing_classes == ["dog"]
    assert MetadataCatalog.list()[-2:] == [BETA, ALPHA]


def test_remove_unknown_name_raises_key_error(clean_names):
    before = MetadataCatalog.list()
    with pytest.raises(KeyError) as excinfo:
        MetadataCatalog.remove(ALPHA)
    assert excinfo.value.args == (ALPHA,)
    assert MetadataCatalog.list() == before

    MetadataCatalog.get(ALPHA)
    MetadataCatalog.remove(ALPHA)
    with pytest.raises(KeyError):
        MetadataCatalog.remove(ALPHA)


def test_str_and_repr_name_the_registered_metadata_in_order(clean_names):
    MetadataCatalog.get(ALPHA)
    MetadataCatalog.get(BETA)

    text = str(MetadataCatalog)
    assert text == PREFIX + ", ".join(MetadataCatalog.list()) + ")"
    assert text.endswith(", {}, {})".format(ALPHA, BETA))
    assert repr(MetadataCatalog) == text

    MetadataCatalog.remove(BETA)
    shorter = str(MetadataCatalog)
    assert shorter.endswith(", {})".format(ALPHA))
    assert BETA not in shorter
    assert len(shorter) == len(text) - len(BETA) - len(", ")


def test_catalog_is_a_dictionary_of_the_metadata(clean_names):
    size = len(MetadataCatalog)
    MetadataCatalog.get(ALPHA).set(thing_classes=["person"])
    assert ALPHA in MetadataCatalog
    assert BETA not in MetadataCatalog
    assert len(MetadataCatalog) == size + 1
    assert MetadataCatalog[ALPHA].thing_classes == ["person"]

    popped = MetadataCatalog.pop(ALPHA)
    assert popped.as_dict() == {"name": ALPHA, "thing_classes": ["person"]}
    assert ALPHA not in MetadataCatalog.list()
    assert len(MetadataCatalog) == size


def test_both_modules_give_the_one_catalog(clean_names):
    MetadataCatalog.get(ALPHA).set(thing_classes=["person"])
    assert catalog_module.MetadataCatalog.get(ALPHA).thing_classes == ["person"]
    assert catalog_module.MetadataCatalog.list() == MetadataCatalog.list()

    catalog_module.MetadataCatalog.get(BETA).set(stuff_classes=["sky"])
    assert MetadataCatalog.get(BETA).as_dict() == {"name": BETA, "stuff_classes": ["sky"]}
    assert str(catalog_module.MetadataCatalog) == str(MetadataCatalog)

    catalog_module.MetadataCatalog.remove(ALPHA)
    assert ALPHA not in MetadataCatalog.list()
    assert BETA in MetadataCatalog.list()
