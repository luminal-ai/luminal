"""Real two-rank DTensor training through the reference backend and Gloo.

A DTensor program's AOT graphs are local computation with PyTorch's
functional collectives between: the reference backend compiles both into the
program, which runs the collectives on the DTensor mesh's process group. What
compiled is read off the compile's log records, in the worker process
(``collect``).
"""

import logging
import time
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from luminal_torch_reference_compiler import Compiler
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor


def collect() -> list[dict]:
    """The facts of every graph compiled from here on in this process."""
    graphs: list[dict] = []

    class Collect(logging.Handler):
        def emit(self, record):
            if (graph := getattr(record, "luminal_graph", None)) is not None:
                graphs.append(graph)

    logger = logging.getLogger("luminal_torch_common")
    logger.setLevel(logging.INFO)
    logger.addHandler(Collect())
    return graphs


def assert_close_to_dense(sharded, dense):
    """``sharded`` is the dense computation with each contraction split over
    the ranks, its partial sums added by the all-reduce. Only the order of
    summation differs, so the two round differently, by an amount relative to
    the magnitudes summed, not to the result: where terms cancel (an input
    gradient of about 5 among elements of about 300), that exceeds the default
    relative tolerance, and by how much depends on the host's CPU kernels. The
    difference is bounded by a few ulps of the largest element instead. The
    comparisons against eager DTensor, which sums in the sharded order, keep
    the default tolerance."""
    scale = dense.detach().abs().max().item()
    torch.testing.assert_close(
        sharded, dense, rtol=0, atol=16 * torch.finfo(dense.dtype).eps * scale
    )


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    try:
        graphs = collect()
        mesh = init_device_mesh("cpu", (2,))
        torch.manual_seed(83)
        full_weight = torch.randn(4, 3)
        weight = torch.nn.Parameter(
            distribute_tensor(full_weight.clone(), mesh, [Shard(0)])
        )
        eager_weight = torch.nn.Parameter(
            distribute_tensor(full_weight.clone(), mesh, [Shard(0)])
        )
        dense_weight = torch.nn.Parameter(full_weight.clone())
        optimizers = [
            torch.optim.SGD([w], lr=0.01) for w in (weight, eager_weight, dense_weight)
        ]

        def model(x, w):
            # Contracting shards produce Partial(sum); DTensor inserts the
            # reduction when a replicated output is requested.
            first = (x @ w).redistribute(placements=[Replicate()]).to_local()
            second = (x @ (w * 0.5)).redistribute(placements=[Replicate()]).to_local()
            return first.square() + second

        compiled = torch.compile(
            model, backend=Compiler(), fullgraph=True, dynamic=False
        )
        for _ in range(2):
            full_x = torch.randn(2, 4)
            x = distribute_tensor(full_x.clone(), mesh, [Shard(1)]).requires_grad_()
            eager_x = distribute_tensor(
                full_x.clone(), mesh, [Shard(1)]
            ).requires_grad_()
            dense_x = full_x.clone().requires_grad_()
            actual = compiled(x, weight)
            eager = model(eager_x, eager_weight)
            dense = (dense_x @ dense_weight).square() + dense_x @ (dense_weight * 0.5)
            torch.testing.assert_close(actual, eager)
            assert_close_to_dense(actual, dense)
            actual.square().sum().backward()
            eager.square().sum().backward()
            dense.square().sum().backward()
            torch.testing.assert_close(
                weight.grad.to_local(), eager_weight.grad.to_local()
            )
            torch.testing.assert_close(x.grad.to_local(), eager_x.grad.to_local())
            assert_close_to_dense(weight.grad.full_tensor(), dense_weight.grad)
            assert_close_to_dense(x.grad.full_tensor(), dense_x.grad)
            for optimizer in optimizers:
                optimizer.step()
                optimizer.zero_grad()
            assert_close_to_dense(weight.full_tensor(), dense_weight)

        # The forward's two reductions are part of its compiled program.
        assert {g["phase"] for g in graphs} == {"forward", "backward"}, graphs
        forward = [op for g in graphs if g["phase"] == "forward" for op in g["ops"]]
        assert sum("all_reduce" in op for op in forward) == 2, forward

        # A dynamic batch: one compile serves every batch size.
        graphs.clear()

        def dynamic_model(x, w):
            return (x @ w).redistribute(placements=[Replicate()]).to_local()

        dynamic_compiled = torch.compile(
            dynamic_model, backend=Compiler(), fullgraph=True, dynamic=True
        )
        with torch.no_grad():
            for batch in (5, 7, 9):
                dense_input = torch.randn(batch, 4)
                sharded = distribute_tensor(dense_input, mesh, [Shard(1)])
                assert_close_to_dense(
                    dynamic_compiled(sharded, weight), dense_input @ dense_weight
                )
        assert [g["phase"] for g in graphs] == ["inference"], graphs
        assert any("all_reduce" in op for op in graphs[0]["ops"]), graphs
    finally:
        dist.destroy_process_group()


def test_two_rank_dtensor_training(tmp_path):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    context = mp.spawn(_worker, args=(rendezvous,), nprocs=2, join=False)
    deadline = time.monotonic() + 240
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                raise TimeoutError("two-rank reference training exceeded 240 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
