def _unavailable(name, dependency, message):
    err = f"Cannot import '{dependency}', therefore '{name}' is not available."
    return err + " " + message if message else err


def create_dummy_class(klass, dependency, message=""):
    """Returns a class that raises ImportError when instantiated or when a class attribute is read."""
    err = _unavailable(klass, dependency, message)

    class _DummyMetaClass(type):
        def __getattr__(_, __):  # noqa: B902
            raise ImportError(err)

    class _Dummy(object, metaclass=_DummyMetaClass):
        def __init__(self, *args, **kwargs):
            raise ImportError(err)

    return _Dummy


def create_dummy_func(func, dependency, message=""):
    """Returns a function that raises ImportError when called."""
    err = _unavailable(func, dependency, message)

    def _dummy(*args, **kwargs):
        raise ImportError(err)

    return _dummy
