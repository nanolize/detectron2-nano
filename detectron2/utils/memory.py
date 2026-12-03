import logging
from contextlib import contextmanager
from functools import wraps
import torch

__all__ = ["retry_if_cuda_oom"]


@contextmanager
def _ignore_torch_cuda_oom():
    try:
        yield
    except RuntimeError as e:
        if "CUDA out of memory. " not in str(e):
            raise


def retry_if_cuda_oom(func):
    """
    Wraps the stateless `func` to retry on CUDA OOM: after emptying the CUDA cache, then with
    the top-level arguments that have `.device` and `.to` moved to the CPU.
    """

    def maybe_to_cpu(x):
        try:
            on_gpu = x.device.type == "cuda" and hasattr(x, "to")
        except AttributeError:
            on_gpu = False
        return x.to(device="cpu") if on_gpu else x

    @wraps(func)
    def wrapped(*args, **kwargs):
        with _ignore_torch_cuda_oom():
            return func(*args, **kwargs)

        torch.cuda.empty_cache()
        with _ignore_torch_cuda_oom():
            return func(*args, **kwargs)

        logging.getLogger(__name__).info(
            "Attempting to copy inputs of {} to CPU due to CUDA OOM".format(str(func))
        )
        return func(
            *(maybe_to_cpu(x) for x in args), **{k: maybe_to_cpu(v) for k, v in kwargs.items()}
        )

    return wrapped
