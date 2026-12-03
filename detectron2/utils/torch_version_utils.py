from packaging import version


def min_torch_version(min_version: str) -> bool:
    try:
        import torch
    except ImportError:
        return False
    return version.parse(torch.__version__.split("+")[0]) >= version.parse(min_version)
