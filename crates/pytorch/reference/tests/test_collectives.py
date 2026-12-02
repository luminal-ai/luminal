"""Three-rank coverage for PyTorch's functional collectives compiled into the
program: the reference backend lowers each onto AllGather and runs it on the
caller's process group. What compiled is read off the compile's log records,
in the worker process (``collect``)."""

import logging
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from luminal_torch_reference_compiler import Compiler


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


def _check(model, value, expected, gradient=None, *, graphs):
    if gradient is not None:
        value = value.detach().requires_grad_()
    graphs.clear()
    compiled = torch.compile(model, backend=Compiler(), fullgraph=True, dynamic=False)
    for _ in range(2):
        result = compiled(value)
        torch.testing.assert_close(result, expected)
        if gradient is not None:
            result.square().sum().backward()
            torch.testing.assert_close(value.grad, gradient)
            value.grad = None
    # The collectives are part of the compiled program.
    assert any("_c10d_functional" in op for g in graphs for op in g["ops"]), graphs
    assert result.data_ptr() != value.data_ptr() or not value.numel()


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=3,
        timeout=timedelta(seconds=60),
    )
    graphs = collect()
    ops = torch.ops._c10d_functional
    group = dist.group.WORLD.group_name
    try:
        # Noncontiguous source, non-power-of-two world, every reduction.
        x = torch.arange(6, dtype=torch.float32).reshape(2, 3).t() + rank + 1
        for reduction in ("sum", "product", "min", "max", "avg"):

            def reduce(value, reduction=reduction):
                return ops.wait_tensor(ops.all_reduce(value, reduction, group))

            peers = torch.stack([x - rank + peer for peer in range(3)])
            expected = {
                "sum": peers.sum(0),
                "product": peers.prod(0),
                "min": peers.amin(0),
                "max": peers.amax(0),
                "avg": peers.mean(0),
            }[reduction]
            _check(reduce, x, expected, graphs=graphs)

        def gather(value):
            return ops.wait_tensor(ops.all_gather_into_tensor(value, 3, group))

        _check(
            gather,
            x,
            torch.cat([x - rank + peer for peer in range(3)]),
            6 * x,
            graphs=graphs,
        )

        def scatter(value):
            return ops.wait_tensor(ops.reduce_scatter_tensor(value, "sum", 3, group))

        _check(
            scatter,
            x,
            (3 * (x - rank) + 3)[rank : rank + 1],
            2 * (3 * (x - rank) + 3),
            graphs=graphs,
        )

        # Equal chunks: rank r receives chunk r of every rank, in rank order.
        value = torch.arange(6, dtype=torch.float32).reshape(3, 2) + 10 * rank

        def exchange(value):
            return ops.wait_tensor(
                ops.all_to_all_single(value, [1, 1, 1], [1, 1, 1], group)
            )

        pieces = [
            (torch.arange(6, dtype=torch.float32).reshape(3, 2) + 10 * peer)[
                rank : rank + 1
            ]
            for peer in range(3)
        ]
        _check(exchange, value, torch.cat(pieces), 2 * value, graphs=graphs)

        # Uneven splits are refused by name: a rank knows its own sizes, not
        # its peers'.
        counts = [[1, 0, 2], [2, 1, 0], [0, 2, 1]]
        ins = counts[rank]
        outs = [row[rank] for row in counts]

        def uneven(value):
            return ops.wait_tensor(ops.all_to_all_single(value, outs, ins, group))

        with pytest.raises(Exception, match="uneven split sizes are not lowered"):
            torch.compile(uneven, backend=Compiler(), fullgraph=True, dynamic=False)(
                value
            )

        # One compile serves every leading size, forward and backward.
        def dynamic_reduce(value):
            return ops.wait_tensor(ops.all_reduce(value, "sum", group))

        def dynamic_gather(value):
            return ops.wait_tensor(ops.all_gather_into_tensor(value, 3, group))

        def dynamic_scatter(value):
            return ops.wait_tensor(ops.reduce_scatter_tensor(value, "sum", 3, group))

        def dynamic_exchange(value):
            splits = [value.shape[0] // 3] * 3
            return ops.wait_tensor(ops.all_to_all_single(value, splits, splits, group))

        for kind, model in enumerate(
            (dynamic_reduce, dynamic_gather, dynamic_scatter, dynamic_exchange)
        ):
            graphs.clear()
            compiled = torch.compile(
                model, backend=Compiler(), fullgraph=True, dynamic=True
            )
            for length in (6, 9, 12):
                value = (
                    torch.arange(length * 2, dtype=torch.float32).reshape(length, 2)
                    + rank
                ).requires_grad_()
                base = value.detach() - rank
                total = 3 * base + 3
                width = length // 3
                if kind == 0:
                    expected, gradient = total, 6 * total
                elif kind == 1:
                    expected, gradient = (
                        torch.cat([base + peer for peer in range(3)]),
                        6 * value.detach(),
                    )
                elif kind == 2:
                    expected, gradient = (
                        total[rank * width : (rank + 1) * width],
                        2 * total,
                    )
                else:
                    start, end = rank * width, (rank + 1) * width
                    expected = torch.cat(
                        [(base + peer)[start:end] for peer in range(3)]
                    )
                    gradient = 2 * value.detach()
                result = compiled(value)
                torch.testing.assert_close(result, expected)
                result.square().sum().backward()
                torch.testing.assert_close(value.grad, gradient)
            # One forward and one backward serve every length.
            assert sorted(g["phase"] for g in graphs) == ["backward", "forward"], (
                kind,
                graphs,
            )

        # A group-relative source differs from the global one; nonmembers
        # do no work.
        subgroup = dist.new_group([0, 2], backend="gloo")
        if rank in (0, 2):
            subgroup_name = subgroup.group_name

            def broadcast(value):
                return ops.wait_tensor(ops.broadcast(value, 1, subgroup_name))

            torch.testing.assert_close(broadcast(x), x - rank + 2)
            _check(broadcast, x, x - rank + 2, graphs=graphs)
        dist.barrier()
        single = dist.new_group([0], backend="gloo")
        if rank == 0:
            single_name = single.group_name

            def singleton(value):
                return ops.wait_tensor(ops.all_reduce(value, "sum", single_name))

            _check(singleton, x, x, graphs=graphs)
    finally:
        dist.destroy_process_group()


def test_three_rank_collectives(tmp_path):
    context = mp.spawn(
        _worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=3, join=False
    )
    deadline = time.monotonic() + 300
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                raise TimeoutError("three-rank collective test exceeded 300 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)
