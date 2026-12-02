"""Search runs every candidate plan on data: the values the call was traced
with, where Dynamo has them. A program that scatters by an index argument
accepts only indices that do not repeat, which made-up data (zeros) does
not satisfy, and the reference runtime refuses a scatter that writes one
element twice. These run against whichever backend is selected.
"""

import importlib

import pytest
import torch
from backend_test_utils import luminal_backend, selected_backend

_TOLERANCE = {"atol": 1e-5, "rtol": 1e-5}


def _write_rows(x, slots, cache, w):
    """Write a row per token into ``cache`` at ``slots``, as a KV cache
    update does, and read the cache back."""
    cache.index_copy_(0, slots, x @ w)
    return cache.sum(0)


def _arguments(device, tokens=3):
    gen = torch.Generator().manual_seed(tokens)
    x = torch.randn(tokens, 4, generator=gen, device="cpu").to(device)
    w = torch.randn(4, 3, generator=gen, device="cpu").to(device)
    slots = torch.tensor([5, 1, 6][:tokens], device=device)
    return x, slots, torch.zeros(8, 3, device=device), w


def _check(fn, device):
    with torch.no_grad():
        x, slots, cache, w = _arguments(device)
        expected_cache = cache.clone()
        expected = _write_rows(x, slots, expected_cache, w)
        torch.testing.assert_close(fn(x, slots, cache, w), expected, **_TOLERANCE)
        torch.testing.assert_close(cache, expected_cache, **_TOLERANCE)


def test_a_scatter_by_an_index_argument_compiles(device):
    _check(torch.compile(_write_rows, backend=luminal_backend, fullgraph=True), device)


def test_a_scatter_by_an_index_argument_aot_compiles(device):
    compiled = torch.compile(_write_rows, backend=luminal_backend, fullgraph=True)
    with torch.no_grad():
        aot = compiled.aot_compile((_arguments(device), {}))
    _check(aot, device)


def test_a_scatter_by_an_index_argument_profiles_at_the_traced_size(device):
    """A stated hint other than the traced size does not change what the
    search runs on: the call's own indices, at the call's own size."""
    from torch.fx.experimental.dynamic_spec import (
        STATIC,
        ShapesSpec,
        ShapeVar,
        TensorSpec,
    )

    tokens = ShapeVar("tokens", min=2, max=8, optimization_hint=5)
    spec = ShapesSpec(
        {
            "x": TensorSpec([tokens, STATIC]),
            "slots": TensorSpec([tokens]),
            "cache": TensorSpec([STATIC, STATIC]),
            "w": TensorSpec([STATIC, STATIC]),
        }
    )
    _check(
        torch.compile(
            _write_rows, backend=luminal_backend, dynamic_shapes=spec, fullgraph=True
        ),
        device,
    )


@pytest.mark.skipif(
    selected_backend() != "reference",
    reason="the reference compiler profiles on stand-in data; CUDA's search binds shapes only",
)
def test_a_search_on_made_up_indices_says_so(device):
    """Compiled from fakes there are no traced values, so the search runs the
    index argument on zeros, and every candidate's scatter writes one element
    twice. The refusal names the argument it made data up for, and why."""
    kept = {}

    def keep(gm, example_inputs):
        kept["gm"] = gm
        kept["fakes"] = [
            node.meta["example_value"]
            for node in gm.graph.nodes
            if node.op == "placeholder"
        ]
        return gm.forward

    x, slots, cache, w = _arguments(device)
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.mark_dynamic(slots, 0)
    with torch.no_grad():
        torch.compile(_write_rows, backend=keep, fullgraph=True)(x, slots, cache, w)
    compiler = importlib.import_module(
        f"luminal_torch_{selected_backend()}_compiler"
    ).Compiler
    with pytest.raises(RuntimeError, match="on made-up data"):
        compiler()(kept["gm"], kept["fakes"])
