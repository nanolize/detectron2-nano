"""DatasetCatalog: registering, fetching, listing and removing dataset functions."""

import pytest

from detectron2.data import DatasetCatalog
from detectron2.data import catalog as catalog_module

ALPHA = "nzc_dataset_catalog_alpha"
BETA = "nzc_dataset_catalog_beta"
PREFIX = "DatasetCatalog(registered datasets: "


@pytest.fixture
def clean_names():
    """Leaves the global catalog without the names these tests register."""
    yield
    for name in (ALPHA, BETA):
        if name in DatasetCatalog:
            DatasetCatalog.pop(name)


def one_record():
    return [{"file_name": "a.jpg", "image_id": 7, "height": 2, "width": 3}]


def other_record():
    return [{"file_name": "b.jpg", "image_id": 8, "height": 4, "width": 5}]


def test_register_then_get_returns_what_the_function_returns(clean_names):
    result = DatasetCatalog.register(ALPHA, one_record)
    assert result is None
    assert DatasetCatalog.get(ALPHA) == [
        {"file_name": "a.jpg", "image_id": 7, "height": 2, "width": 3}
    ]


def test_register_does_not_call_and_every_get_calls_again(clean_names):
    calls = []

    def counting():
        calls.append("called")
        return [{"image_id": len(calls)}]

    DatasetCatalog.register(ALPHA, counting)
    assert calls == []
    assert DatasetCatalog.get(ALPHA) == [{"image_id": 1}]
    assert DatasetCatalog.get(ALPHA) == [{"image_id": 2}]
    assert DatasetCatalog.get(ALPHA) == [{"image_id": 3}]
    assert calls == ["called", "called", "called"]


def test_get_returns_an_empty_dataset_as_it_is(clean_names):
    DatasetCatalog.register(ALPHA, list)
    assert DatasetCatalog.get(ALPHA) == []


def test_list_grows_in_registration_order(clean_names):
    before = DatasetCatalog.list()
    assert isinstance(before, list)
    assert ALPHA not in before
    assert BETA not in before

    DatasetCatalog.register(BETA, other_record)
    assert DatasetCatalog.list() == before + [BETA]
    DatasetCatalog.register(ALPHA, one_record)
    assert DatasetCatalog.list() == before + [BETA, ALPHA]


def test_list_is_a_copy_of_the_registered_names(clean_names):
    DatasetCatalog.register(ALPHA, one_record)
    names = DatasetCatalog.list()
    names.clear()
    assert ALPHA in DatasetCatalog.list()
    assert DatasetCatalog.get(ALPHA) == one_record()


def test_register_same_name_twice_is_refused_and_keeps_the_first(clean_names):
    DatasetCatalog.register(ALPHA, one_record)
    with pytest.raises(AssertionError) as excinfo:
        DatasetCatalog.register(ALPHA, other_record)
    assert str(excinfo.value) == "Dataset '{}' is already registered!".format(ALPHA)
    assert DatasetCatalog.get(ALPHA) == one_record()
    assert DatasetCatalog.list().count(ALPHA) == 1


@pytest.mark.parametrize("not_a_function", [None, 3, "a string", [{"image_id": 1}]])
def test_register_refuses_what_is_not_callable(clean_names, not_a_function):
    before = DatasetCatalog.list()
    with pytest.raises(AssertionError) as excinfo:
        DatasetCatalog.register(ALPHA, not_a_function)
    assert str(excinfo.value) == "You must register a function with `DatasetCatalog.register`!"
    assert DatasetCatalog.list() == before
    assert ALPHA not in DatasetCatalog


def test_get_unregistered_name_names_the_available_datasets(clean_names):
    available = DatasetCatalog.list()
    with pytest.raises(KeyError) as excinfo:
        DatasetCatalog.get(ALPHA)
    assert excinfo.value.args == (
        "Dataset '{}' is not registered! Available datasets are: {}".format(
            ALPHA, ", ".join(available)
        ),
    )

    DatasetCatalog.register(BETA, other_record)
    with pytest.raises(KeyError) as excinfo:
        DatasetCatalog.get(ALPHA)
    message = excinfo.value.args[0]
    assert message.startswith(
        "Dataset '{}' is not registered! Available datasets are: ".format(ALPHA)
    )
    assert message.endswith(", " + BETA)


def test_error_of_the_dataset_function_passes_through_get(clean_names):
    def failing():
        raise ValueError("broken dataset")

    DatasetCatalog.register(ALPHA, failing)
    with pytest.raises(ValueError) as excinfo:
        DatasetCatalog.get(ALPHA)
    assert str(excinfo.value) == "broken dataset"
    assert ALPHA in DatasetCatalog.list()


def test_remove_then_get_fails_and_the_name_can_be_registered_again(clean_names):
    DatasetCatalog.register(ALPHA, one_record)
    DatasetCatalog.register(BETA, other_record)

    assert DatasetCatalog.remove(ALPHA) is None
    assert ALPHA not in DatasetCatalog.list()
    assert BETA in DatasetCatalog.list()
    with pytest.raises(KeyError) as excinfo:
        DatasetCatalog.get(ALPHA)
    assert excinfo.value.args[0].startswith("Dataset '{}' is not registered!".format(ALPHA))

    DatasetCatalog.register(ALPHA, other_record)
    assert DatasetCatalog.get(ALPHA) == other_record()
    assert DatasetCatalog.list()[-2:] == [BETA, ALPHA]


def test_remove_unregistered_name_raises_key_error(clean_names):
    before = DatasetCatalog.list()
    with pytest.raises(KeyError) as excinfo:
        DatasetCatalog.remove(ALPHA)
    assert excinfo.value.args == (ALPHA,)
    assert DatasetCatalog.list() == before

    DatasetCatalog.register(ALPHA, one_record)
    DatasetCatalog.remove(ALPHA)
    with pytest.raises(KeyError):
        DatasetCatalog.remove(ALPHA)


def test_str_and_repr_name_the_registered_datasets_in_order(clean_names):
    DatasetCatalog.register(ALPHA, one_record)
    DatasetCatalog.register(BETA, other_record)

    text = str(DatasetCatalog)
    assert text == PREFIX + ", ".join(DatasetCatalog.list()) + ")"
    assert text.endswith(", {}, {})".format(ALPHA, BETA))
    assert repr(DatasetCatalog) == text

    DatasetCatalog.remove(ALPHA)
    shorter = str(DatasetCatalog)
    assert shorter.endswith(", {})".format(BETA))
    assert ALPHA not in shorter
    assert len(shorter) == len(text) - len(ALPHA) - len(", ")


def test_catalog_is_a_dictionary_of_the_registered_functions(clean_names):
    size = len(DatasetCatalog)
    DatasetCatalog.register(ALPHA, one_record)
    assert ALPHA in DatasetCatalog
    assert BETA not in DatasetCatalog
    assert len(DatasetCatalog) == size + 1
    assert DatasetCatalog[ALPHA]() == one_record()

    popped = DatasetCatalog.pop(ALPHA)
    assert popped() == one_record()
    assert ALPHA not in DatasetCatalog.list()
    assert len(DatasetCatalog) == size


def test_both_modules_give_the_one_catalog(clean_names):
    DatasetCatalog.register(ALPHA, one_record)
    assert catalog_module.DatasetCatalog.get(ALPHA) == one_record()
    assert catalog_module.DatasetCatalog.list() == DatasetCatalog.list()

    catalog_module.DatasetCatalog.register(BETA, other_record)
    assert DatasetCatalog.get(BETA) == other_record()
    assert str(catalog_module.DatasetCatalog) == str(DatasetCatalog)

    catalog_module.DatasetCatalog.remove(ALPHA)
    assert ALPHA not in DatasetCatalog.list()
    assert BETA in DatasetCatalog.list()
