import collections
import os.path

import pytest

import detectron2
from detectron2.utils.registry import Registry, locate


# ---------------------------------------------------------------- locate


def test_locate_returns_objects_by_dotted_name():
    assert locate("builtins.len") == len
    assert locate("collections.OrderedDict") == collections.OrderedDict
    assert locate("os.path.join") == os.path.join
    # an attribute of a class inside a module
    assert locate("collections.OrderedDict.fromkeys") == collections.OrderedDict.fromkeys


def test_locate_finds_names_of_the_project_itself():
    assert locate("detectron2.utils.registry.locate") == locate
    assert locate("detectron2.utils.registry.Registry") == Registry
    assert locate("detectron2.__version__") == "0.6"
    assert locate("detectron2") == detectron2


def test_locate_resolves_module_and_qualname_of_torch_optimizer():
    import torch

    assert locate("torch.optim.SGD") == torch.optim.SGD
    assert locate("torch.optim.sgd.SGD") == torch.optim.SGD


@pytest.mark.parametrize(
    "name",
    [
        "asdf",
        "torch.SGD",
        "detectron2.no_such_name_here",
        "detectron2.utils.registry.no_such_name_here",
        "builtins.len.no_such_attribute",
    ],
)
def test_locate_raises_import_error_for_unknown_names(name):
    with pytest.raises(ImportError):
        locate(name)


def test_locate_same_name_twice_gives_equal_result_and_failure_does_not_stick():
    first = locate("collections.Counter")
    with pytest.raises(ImportError):
        locate("collections.NoSuchCounter")
    second = locate("collections.Counter")
    assert first == second == collections.Counter


def test_version_is_a_string_constant():
    assert detectron2.__version__ == "0.6"
    assert isinstance(detectron2.__version__, str)


# ---------------------------------------------------------------- Registry


def test_registry_register_as_decorator_returns_the_object():
    reg = Registry("THINGS")

    @reg.register()
    class Foo:
        pass

    @reg.register()
    def make_bar():
        return "bar"

    assert reg.get("Foo") == Foo
    assert reg.get("make_bar") == make_bar
    # the decorator hands back what it decorated, still usable
    assert make_bar() == "bar"
    assert isinstance(Foo(), Foo)


def test_registry_register_as_function_call_returns_none():
    reg = Registry("THINGS")

    class Foo:
        pass

    assert reg.register(Foo) is None
    assert reg.get("Foo") == Foo


def test_registry_contains_and_iteration_follow_registration_order():
    reg = Registry("ORDERED")
    assert list(reg) == []
    assert "zeta" not in reg

    def zeta():
        pass

    def alpha():
        pass

    reg.register(zeta)
    reg.register(alpha)
    assert "zeta" in reg
    assert "alpha" in reg
    assert "beta" not in reg
    assert list(reg) == [("zeta", zeta), ("alpha", alpha)]
    assert dict(reg) == {"zeta": zeta, "alpha": alpha}


def test_registry_duplicate_name_is_rejected_and_keeps_first_object():
    reg = Registry("DUP")

    def thing():
        return 1

    first = thing
    reg.register(first)

    def thing():  # noqa: F811 - same __name__, another object
        return 2

    with pytest.raises(AssertionError) as info:
        reg.register(thing)
    assert str(info.value) == "An object named 'thing' was already registered in 'DUP' registry!"
    with pytest.raises(AssertionError):
        reg.register()(thing)
    assert reg.get("thing")() == 1
    assert [name for name, obj in reg] == ["thing"]


def test_registry_get_unknown_name_raises_key_error_with_registry_name():
    reg = Registry("EMPTY")
    with pytest.raises(KeyError) as info:
        reg.get("missing")
    assert info.value.args == ("No object named 'missing' found in 'EMPTY' registry!",)

    def present():
        pass

    reg.register(present)
    assert reg.get("present") == present
    with pytest.raises(KeyError):
        reg.get("missing")


def test_registries_are_independent_of_each_other():
    one = Registry("ONE")
    two = Registry("TWO")

    def shared():
        pass

    one.register(shared)
    assert "shared" in one
    assert "shared" not in two
    # the same name can be registered in a second registry
    two.register(shared)
    assert two.get("shared") == shared


def test_registry_repr_and_str_show_name_and_table_of_entries():
    reg = Registry("SHOWN")
    empty = repr(reg)
    assert empty.splitlines()[0] == "Registry of SHOWN:"

    reg.register(len)
    text = repr(reg)
    lines = text.splitlines()
    assert lines[0] == "Registry of SHOWN:"
    assert str(reg) == text
    # a grid with a header row and one row for the entry
    header = [cell.strip() for cell in lines[2].strip("│").split("│")]
    assert header == ["Names", "Objects"]
    row = [cell.strip() for cell in lines[4].strip("│").split("│")]
    assert row == ["len", "<built-in function len>"]
