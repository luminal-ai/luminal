"""The caller's process groups, as the transport of a program's collectives.

A compiled program communicates through AllGather (its collectives are
lowered onto it). While a call runs, the runtime binds each process group the
program names to these functions: an exchange is PyTorch's own collective on
that group, so the program communicates on the groups the caller set up, a
DTensor mesh's among them.
"""

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import _resolve_process_group


def size(group_name: str) -> int:
    """The number of ranks in the process group torch names ``group_name``."""
    return dist.get_world_size(_resolve_process_group(group_name))


def all_gather(group_name: str, data: bytes, width: int) -> bytes:
    """Every rank's ``data`` (each the same length), concatenated in the
    group's rank order."""
    group = _resolve_process_group(group_name)
    local = (
        torch.frombuffer(bytearray(data), dtype=torch.uint8)
        if data
        else (torch.empty(0, dtype=torch.uint8))
    )
    gathered = [torch.empty_like(local) for _ in range(width)]
    dist.all_gather(gathered, local, group=group)
    return torch.cat(gathered).numpy().tobytes()
