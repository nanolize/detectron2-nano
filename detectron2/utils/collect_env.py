import importlib
import numpy as np
import os
import re
import subprocess
import sys
from collections import defaultdict
import PIL
import torch
import torchvision
from tabulate import tabulate

__all__ = ["collect_env_info"]


def collect_torch_env():
    try:
        import torch.__config__

        return torch.__config__.show()
    except ImportError:
        from torch.utils.collect_env import get_pretty_env_info

        return get_pretty_env_info()


def get_env_module():
    var_name = "DETECTRON2_ENV_MODULE"
    return var_name, os.environ.get(var_name, "<not set>")


def detect_compute_compatibility(CUDA_HOME, so_file):
    """The CUDA architectures a shared library was compiled for, e.g. "6.0, 7.5"."""
    try:
        cuobjdump = os.path.join(CUDA_HOME, "bin", "cuobjdump")
        if not os.path.isfile(cuobjdump):
            return so_file + "; cannot find cuobjdump"
        output = subprocess.check_output(
            "'{}' --list-elf '{}'".format(cuobjdump, so_file), shell=True
        )
        lines = output.decode("utf-8").strip().split("\n")
        arch = {".".join(re.findall(r"\.sm_([0-9]*)\.", line)[0]) for line in lines}
        return ", ".join(sorted(arch))
    except Exception:
        return so_file


def _command_line(command, line):
    """The given line of a shell command's output, or "Not found" when it fails."""
    try:
        return subprocess.check_output(command, shell=True).decode("utf-8").strip().split("\n")[line]
    except subprocess.SubprocessError:
        return "Not found"


def _version_of(module_name):
    module = importlib.import_module(module_name)
    return module_name, module.__version__


def collect_env_info():
    has_gpu = torch.cuda.is_available()  # also true for ROCm

    # Both can be None although the runtime libraries work.
    from torch.utils.cpp_extension import CUDA_HOME, ROCM_HOME

    has_rocm = getattr(torch.version, "hip", None) is not None and ROCM_HOME is not None
    has_cuda = has_gpu and not has_rocm

    data = [
        ("sys.platform", sys.platform),
        ("Python", sys.version.replace("\n", "")),
        ("numpy", np.__version__),
    ]
    add = data.append

    try:
        import detectron2  # noqa

        add(("detectron2", detectron2.__version__ + " @" + os.path.dirname(detectron2.__file__)))
    except ImportError:
        add(("detectron2", "failed to import"))
    except AttributeError:
        add(("detectron2", "imported a wrong installation"))

    try:
        import detectron2._C as _C
    except ImportError as e:
        add(("detectron2._C", f"not built correctly: {e}"))

        # The extension did not build: report the system compilers instead.
        if sys.platform != "win32":
            add(
                (
                    "Compiler ($CXX)",
                    _command_line("'{}' --version".format(os.environ.get("CXX", "c++")), 0),
                )
            )
            if has_cuda and CUDA_HOME is not None:
                nvcc = os.path.join(CUDA_HOME, "bin", "nvcc")
                add(("CUDA compiler", _command_line("'{}' -V".format(nvcc), -1)))
        if has_cuda and sys.platform != "win32":
            try:
                so_file = importlib.util.find_spec("detectron2._C").origin
            except (ImportError, AttributeError):
                pass
            else:
                add(("detectron2 arch flags", detect_compute_compatibility(CUDA_HOME, so_file)))
    else:
        add(("Compiler", _C.get_compiler_version()))
        add(("CUDA compiler", _C.get_cuda_version()))  # cuda or hip
        if has_cuda and getattr(_C, "has_cuda", lambda: True)():
            add(("detectron2 arch flags", detect_compute_compatibility(CUDA_HOME, _C.__file__)))

    add(get_env_module())
    add(("PyTorch", torch.__version__ + " @" + os.path.dirname(torch.__file__)))
    add(("PyTorch debug build", torch.version.debug))
    try:
        add(("torch._C._GLIBCXX_USE_CXX11_ABI", torch._C._GLIBCXX_USE_CXX11_ABI))
    except Exception:
        pass

    add(("GPU available", "Yes" if has_gpu else "No: torch.cuda.is_available() == False"))
    if has_gpu:
        devices = defaultdict(list)
        for k in range(torch.cuda.device_count()):
            cap = ".".join(str(x) for x in torch.cuda.get_device_capability(k))
            devices[torch.cuda.get_device_name(k) + f" (arch={cap})"].append(str(k))
        for name, devids in devices.items():
            add(("GPU " + ",".join(devids), name))

        def home(var_name, path):
            valid = path and os.path.isdir(path)
            return var_name, str(path) + ("" if valid else " - invalid!")

        if has_rocm:
            add(home("ROCM_HOME", ROCM_HOME))
        else:
            try:
                from torch.utils.collect_env import get_nvidia_driver_version, run as _run

                add(("Driver version", get_nvidia_driver_version(_run)))
            except Exception:
                pass
            add(home("CUDA_HOME", CUDA_HOME))

            cuda_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", None)
            if cuda_arch_list:
                add(("TORCH_CUDA_ARCH_LIST", cuda_arch_list))
    add(("Pillow", PIL.__version__))

    try:
        add(
            (
                "torchvision",
                str(torchvision.__version__) + " @" + os.path.dirname(torchvision.__file__),
            )
        )
        if has_cuda:
            try:
                torchvision_C = importlib.util.find_spec("torchvision._C").origin
                add(("torchvision arch flags", detect_compute_compatibility(CUDA_HOME, torchvision_C)))
            except (ImportError, AttributeError):
                add(("torchvision._C", "Not found"))
    except AttributeError:
        add(("torchvision", "unknown"))

    for name in ("fvcore", "iopath"):
        try:
            add(_version_of(name))
        except (ImportError, AttributeError):
            pass
    try:
        add(_version_of("cv2"))
    except (ImportError, AttributeError):
        add(("cv2", "Not found"))
    return tabulate(data) + "\n" + collect_torch_env()


def test_nccl_ops():
    num_gpu = torch.cuda.device_count()
    if os.access("/tmp", os.W_OK):
        import torch.multiprocessing as mp

        dist_url = "file:///tmp/nccl_tmp_file"
        print("Testing NCCL connectivity ... this should not hang.")
        mp.spawn(_test_nccl_worker, nprocs=num_gpu, args=(num_gpu, dist_url), daemon=False)
        print("NCCL succeeded.")


def _test_nccl_worker(rank, num_gpu, dist_url):
    import torch.distributed as dist

    dist.init_process_group(backend="NCCL", init_method=dist_url, rank=rank, world_size=num_gpu)
    dist.barrier(device_ids=[rank])


def main() -> None:
    global x
    try:
        from detectron2.utils.collect_env import collect_env_info as f

        print(f())
    except ImportError:
        print(collect_env_info())

    if torch.cuda.is_available():
        num_gpu = torch.cuda.device_count()
        for k in range(num_gpu):
            device = f"cuda:{k}"
            try:
                x = torch.tensor([1, 2.0], dtype=torch.float32).to(device)
            except Exception as e:
                print(
                    f"Unable to copy tensor to device={device}: {e}. "
                    "Your CUDA environment is broken."
                )
        if num_gpu > 1:
            test_nccl_ops()


if __name__ == "__main__":
    main()  # pragma: no cover
