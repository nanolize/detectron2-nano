# Stands for tests/test_registry.py::TestLocate::{test_inside_class,test_builtin,
# test_pytorch_optim,test_failure}.  The original built the dotted name with a private
# helper; here the name is written the way ``locate`` documents it:
# ``{x.__module__}.{x.__qualname__}`` (or the shorter public path the helper produced).
import unittest
import torch

from detectron2.utils.registry import locate


class A:
    class B:
        pass


class TestLocate(unittest.TestCase):
    def test_inside_class(self):
        # requires using __qualname__ instead of __name__
        obj = A.B
        name = "{}.{}".format(obj.__module__, obj.__qualname__)
        self.assertTrue(name.endswith(".A.B"))
        newobj = locate(name)
        self.assertIs(obj, newobj)

    def test_builtin(self):
        self.assertIs(len, locate("builtins.len"))
        self.assertIs(dict, locate("builtins.dict"))
        self.assertIs(len, locate("{}.{}".format(len.__module__, len.__qualname__)))
        self.assertIs(dict, locate("{}.{}".format(dict.__module__, dict.__qualname__)))

    def test_pytorch_optim(self):
        # pydoc.locate does not work for it
        obj = torch.optim.SGD
        # the shortened name the original test located
        self.assertIs(obj, locate("torch.optim.SGD"))
        # the full ``{__module__}.{__qualname__}`` name
        self.assertIs(obj, locate("{}.{}".format(obj.__module__, obj.__qualname__)))
        # a too short prefix is no object: the original relied on ImportError here
        with self.assertRaises(ImportError):
            locate("torch.SGD")

    def test_failure(self):
        with self.assertRaises(ImportError):
            locate("asdf")
