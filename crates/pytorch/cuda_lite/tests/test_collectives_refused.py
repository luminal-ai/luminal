"""The CUDA backend does not run collectives yet (LUM-902): a graph that
contains one is refused by name, before anything is translated."""

import pytest
import torch
import torch.distributed as dist
from luminal_torch_cuda_lite_compiler import Compiler


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_a_graph_with_a_collective_is_refused_by_name(tmp_path):
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=0,
        world_size=1,
    )
    try:
        ops = torch.ops._c10d_functional
        group = dist.group.WORLD.group_name

        def reduce(value):
            return ops.wait_tensor(ops.all_reduce(value * 2, "sum", group))

        compiled = torch.compile(reduce, backend=Compiler(), fullgraph=True)
        with pytest.raises(Exception, match=r"LUM-902.*all_reduce"):
            compiled(torch.ones(4, device="cuda"))
    finally:
        dist.destroy_process_group()
