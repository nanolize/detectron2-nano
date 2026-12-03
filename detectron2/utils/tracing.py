import inspect
import torch

from detectron2.utils.env import TORCH_VERSION

try:
    from torch.fx._symbolic_trace import is_fx_tracing as is_fx_tracing_current

    tracing_current_exists = True
except ImportError:
    tracing_current_exists = False

try:
    from torch.fx._symbolic_trace import _orig_module_call

    tracing_legacy_exists = True
except ImportError:
    tracing_legacy_exists = False


@torch.jit.ignore
def is_fx_tracing_legacy() -> bool:
    return torch.nn.Module.__call__ is not _orig_module_call


def is_fx_tracing() -> bool:
    if torch.jit.is_scripting():
        return False
    if TORCH_VERSION >= (1, 10) and tracing_current_exists:
        return is_fx_tracing_current()
    if tracing_legacy_exists:
        return is_fx_tracing_legacy()
    return False


def assert_fx_safe(condition: bool, message: str) -> torch.Tensor:
    """
    An assert that is skipped under scripting and FX tracing. A string `condition` is
    eval()ed. Returns a tensor for PyTorch <= 1.8.
    """
    if torch.jit.is_scripting() or is_fx_tracing():
        return torch.zeros(1)
    return _do_assert_fx_safe(condition, message)


def _do_assert_fx_safe(condition: bool, message: str) -> torch.Tensor:
    try:
        if isinstance(condition, str):
            frame = inspect.currentframe().f_back
            condition = eval(condition, frame.f_globals, frame.f_locals)
        torch._assert(condition, message)
        return torch.ones(1)
    except torch.fx.proxy.TraceError as e:
        print(
            "Found a non-FX compatible assertion. Skipping the check. Failure is shown below"
            + str(e)
        )
