import copy
import logging
import types
from collections import UserDict
from typing import List

from detectron2.utils.logger import log_first_n

__all__ = ["DatasetCatalog", "MetadataCatalog", "Metadata"]


class _Catalog(UserDict):
    def list(self) -> List[str]:
        return list(self.keys())

    def remove(self, name):
        """Alias of ``pop``."""
        self.pop(name)

    def __str__(self):
        return self._description.format(", ".join(self.keys()))

    __repr__ = __str__


class _DatasetCatalog(_Catalog):
    """
    A global dictionary from dataset names (e.g. "coco_2014_train") to functions that return
    the dataset as a `list[dict]`, so that configs can choose datasets by name.
    """

    _description = "DatasetCatalog(registered datasets: {})"

    def register(self, name, func):
        """func: takes no arguments and returns a list of dicts, the same on every call."""
        assert callable(func), "You must register a function with `DatasetCatalog.register`!"
        assert name not in self, "Dataset '{}' is already registered!".format(name)
        self[name] = func

    def get(self, name):
        """Calls the function registered for `name`."""
        try:
            f = self[name]
        except KeyError as e:
            raise KeyError(
                "Dataset '{}' is not registered! Available datasets are: {}".format(
                    name, ", ".join(list(self.keys()))
                )
            ) from e
        return f()


DatasetCatalog = _DatasetCatalog()
DatasetCatalog.__doc__ = (
    _DatasetCatalog.__doc__
    + """
    .. automethod:: detectron2.data.catalog.DatasetCatalog.register
    .. automethod:: detectron2.data.catalog.DatasetCatalog.get
"""
)


# log_first_n counts per call site: reads and writes of old names each get their own 10
# warnings, so Metadata logs this from two separate calls.
_RENAMED_MSG = "Metadata '{}' was renamed to '{}'!"


class Metadata(types.SimpleNamespace):
    """
    Attributes of a dataset, shared through MetadataCatalog. An attribute, once set, cannot
    be changed to a different value.
    """

    # A class-level default, so that `self.name` in error messages never reaches __getattr__.
    name: str = "N/A"

    _RENAMED = {
        "class_names": "thing_classes",
        "dataset_id_to_contiguous_id": "thing_dataset_id_to_contiguous_id",
        "stuff_class_names": "stuff_classes",
    }

    def __getattr__(self, key):
        if key in self._RENAMED:
            new_key = self._RENAMED[key]
            log_first_n(logging.WARNING, _RENAMED_MSG.format(key, new_key), n=10)
            return getattr(self, new_key)

        # Every metadata has "name"; with nothing else it is empty.
        if len(self.__dict__) > 1:
            raise AttributeError(
                "Attribute '{}' does not exist in the metadata of dataset '{}'. Available "
                "keys are {}.".format(key, self.name, str(self.__dict__.keys()))
            )
        raise AttributeError(
            f"Attribute '{key}' does not exist in the metadata of dataset '{self.name}': "
            "metadata is empty."
        )

    def __setattr__(self, key, val):
        if key in self._RENAMED:
            new_key = self._RENAMED[key]
            log_first_n(logging.WARNING, _RENAMED_MSG.format(key, new_key), n=10)
            setattr(self, new_key, val)

        try:
            oldval = getattr(self, key)
        except AttributeError:
            super().__setattr__(key, val)
        else:
            assert oldval == val, (
                "Attribute '{}' in the metadata of '{}' cannot be set "
                "to a different value!\n{} != {}".format(key, self.name, oldval, val)
            )

    def as_dict(self):
        """A shallow copy of the attributes."""
        return copy.copy(self.__dict__)

    def set(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        return self

    def get(self, key, default=None):
        try:
            return getattr(self, key)
        except AttributeError:
            return default


class _MetadataCatalog(_Catalog):
    """
    A global dictionary from dataset names to their :class:`Metadata`, each a singleton that
    is created on first access. Meant for constants that the whole program shares, e.g.
    the class names of COCO.
    """

    _description = "MetadataCatalog(registered metadata: {})"

    def get(self, name):
        """Returns the Metadata of `name`, creating an empty one if needed."""
        assert len(name)
        r = super().get(name, None)
        if r is None:
            r = self[name] = Metadata(name=name)
        return r


MetadataCatalog = _MetadataCatalog()
MetadataCatalog.__doc__ = (
    _MetadataCatalog.__doc__
    + """
    .. automethod:: detectron2.data.catalog.MetadataCatalog.get
"""
)
