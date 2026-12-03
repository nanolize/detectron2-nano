import cloudpickle


class PicklableWrapper:
    """Pickles the wrapped object (typically a closure) with cloudpickle."""

    def __init__(self, obj):
        while isinstance(obj, PicklableWrapper):
            obj = obj._obj
        self._obj = obj

    def __reduce__(self):
        return cloudpickle.loads, (cloudpickle.dumps(self._obj),)

    def __call__(self, *args, **kwargs):
        return self._obj(*args, **kwargs)

    def __getattr__(self, attr):
        if attr == "_obj":
            raise AttributeError(attr)
        return getattr(self._obj, attr)
