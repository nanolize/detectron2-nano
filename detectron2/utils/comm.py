import functools
import numpy as np
import torch
import torch.distributed as dist

_LOCAL_PROCESS_GROUP = None
_MISSING_LOCAL_PG_ERROR = (
    "Local process group is not yet created! Please use detectron2's `launch()` "
    "to start processes and initialize pytorch process group. If you need to start "
    "processes in other ways, please call comm.create_local_process_group("
    "num_workers_per_machine) after calling torch.distributed.init_process_group()."
)


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if _distributed() else 1


def get_rank() -> int:
    return dist.get_rank() if _distributed() else 0


@functools.lru_cache()
def create_local_process_group(num_workers_per_machine: int) -> None:
    """
    Creates the group of the ranks of this machine. Contains a barrier: all processes
    have to call it.
    """
    global _LOCAL_PROCESS_GROUP
    assert _LOCAL_PROCESS_GROUP is None
    assert get_world_size() % num_workers_per_machine == 0
    machine_rank = get_rank() // num_workers_per_machine
    for i in range(get_world_size() // num_workers_per_machine):
        pg = dist.new_group(
            list(range(i * num_workers_per_machine, (i + 1) * num_workers_per_machine))
        )
        if i == machine_rank:
            _LOCAL_PROCESS_GROUP = pg


def get_local_process_group():
    assert _LOCAL_PROCESS_GROUP is not None, _MISSING_LOCAL_PG_ERROR
    return _LOCAL_PROCESS_GROUP


def get_local_rank() -> int:
    if not _distributed():
        return 0
    return dist.get_rank(group=get_local_process_group())


def get_local_size() -> int:
    if not _distributed():
        return 1
    return dist.get_world_size(group=get_local_process_group())


def is_main_process() -> bool:
    return get_rank() == 0


def synchronize():
    if get_world_size() == 1:
        return
    if dist.get_backend() == dist.Backend.NCCL:
        # device_ids is valid for NCCL only, where it avoids a warning.
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()


@functools.lru_cache()
def _get_global_gloo_group():
    if dist.get_backend() == "nccl":
        return dist.new_group(backend="gloo")
    return dist.group.WORLD


def _group_size(group):
    """(group, size), the group defaulting to a gloo one of all ranks."""
    if get_world_size() == 1:
        return group, 1
    if group is None:
        group = _get_global_gloo_group()
    return group, dist.get_world_size(group)


def all_gather(data, group=None):
    """Returns the picklable `data` of every rank of the group, as a list."""
    group, size = _group_size(group)
    if size == 1:
        return [data]
    output = [None] * size
    dist.all_gather_object(output, data, group=group)
    return output


def gather(data, dst=0, group=None):
    """Like all_gather, but only rank `dst` receives the list; other ranks get []."""
    group, size = _group_size(group)
    if size == 1:
        return [data]
    output = [None] * size if dist.get_rank(group=group) == dst else None
    dist.gather_object(data, output, dst=dst, group=group)
    return output or []


def shared_random_seed():
    """A random int, the same on all workers. All of them have to call it."""
    return all_gather(np.random.randint(2**31))[0]


def reduce_dict(input_dict, average=True):
    """
    Sums or averages the scalar CUDA tensors of the dict over all processes; only rank 0
    gets the result.
    """
    world_size = get_world_size()
    if world_size < 2:
        return input_dict
    with torch.no_grad():
        names = sorted(input_dict.keys())
        values = torch.stack([input_dict[k] for k in names], dim=0)
        dist.reduce(values, dst=0)
        if dist.get_rank() == 0 and average:
            values /= world_size
        return dict(zip(names, values))
