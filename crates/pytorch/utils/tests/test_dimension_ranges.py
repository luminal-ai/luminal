"""A dimension's range and the size search profiles it at are stated with
torch's own API: ``ShapeVar(min=, max=, optimization_hint=)`` in a
``ShapesSpec`` for ``torch.compile``, and ``torch._dynamo.mark_dynamic(min=,
max=, hint_override=)``, which ``aot_compile`` also takes. A compiled graph's
dimension table is that range, and a call outside it is refused.
"""

import pytest
import torch
from backend_test_utils import compiled_graphs, luminal_backend
from luminal_torch_common.dimensions import profile_value, traced_sizes
from torch._dynamo.source import LocalSource
from torch.fx.experimental.dynamic_spec import STATIC, ShapesSpec, ShapeVar, TensorSpec
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

_TOLERANCE = {"atol": 1e-4, "rtol": 1e-4}


def _scaled(x, w):
    return torch.relu(x @ w) * 2


def _inputs(rows, device):
    gen = torch.Generator().manual_seed(rows)
    return (
        torch.randn(rows, 16, generator=gen, device="cpu").to(device),
        torch.randn(16, 8, generator=torch.Generator().manual_seed(0), device="cpu").to(
            device
        ),
    )


def test_a_shapes_spec_range_is_the_dimension_table(device, caplog):
    graphs = compiled_graphs(caplog)
    rows = ShapeVar("rows", min=4, max=64, optimization_hint=24)
    compiled = torch.compile(
        _scaled,
        backend=luminal_backend,
        dynamic_shapes=ShapesSpec({"x": TensorSpec([rows, STATIC])}),
        fullgraph=True,
    )
    with torch.no_grad():
        for size in (4, 24, 64):
            args = _inputs(size, device)
            torch.testing.assert_close(compiled(*args), _scaled(*args), **_TOLERANCE)
    (graph,) = graphs
    assert list(graph["dimensions"].values()) == [(4, 64)]


def test_a_mark_dynamic_range_reaches_aot_compile(device, caplog):
    """``aot_compile`` in torch 2.14 does not take ``dynamic_shapes``;
    ``mark_dynamic`` states the same range and hint on the example."""
    graphs = compiled_graphs(caplog)
    compiled = torch.compile(_scaled, backend=luminal_backend, fullgraph=True)
    example = _inputs(24, device)
    torch._dynamo.mark_dynamic(example[0], 0, min=4, max=64, hint_override=24)
    with torch.no_grad():
        aot = compiled.aot_compile((example, {}))
        for size in (4, 33, 64):
            args = _inputs(size, device)
            torch.testing.assert_close(aot(*args), _scaled(*args), **_TOLERANCE)
    (graph,) = graphs
    assert list(graph["dimensions"].values()) == [(4, 64)]


def _spec_symbol(**spec):
    """A dimension made the way ``ShapesSpec`` makes one: an unbacked symbol
    that is a graph input."""

    def f(x):
        return (x + 1,)

    rows = ShapeVar("rows", **spec)
    traced = make_fx(
        f,
        tracing_mode="fake",
        dynamic_shapes=ShapesSpec({"x": TensorSpec([rows, STATIC])}),
    )(torch.empty(20, 4))
    (x,) = [n.meta["val"] for n in traced.graph.nodes if n.op == "placeholder"]
    return x.shape[0]


def test_a_stated_hint_is_the_profiling_size():
    assert profile_value(_spec_symbol(min=8, max=32, optimization_hint=20)) == 20


def test_a_dimension_without_a_hint_profiles_at_its_smallest_size_from_two():
    assert profile_value(_spec_symbol(min=8, max=32)) == 8
    assert profile_value(_spec_symbol(min=0, max=32)) == 2


def test_a_traced_size_is_the_profiling_size():
    env = ShapeEnv()
    size = env.create_symintnode(
        env.create_symbol(17, LocalSource("rows"), dynamic_dim=DimDynamic.DYNAMIC),
        hint=17,
    )
    assert profile_value(size) == 17
    assert profile_value(size * 2 + 1) == 35


def test_a_size_computed_from_data_has_no_profiling_size():
    env = ShapeEnv()
    with pytest.raises(TypeError, match="data-dependent dimension"):
        profile_value(env.create_unbacked_symint())


def test_a_traced_call_is_the_profiling_size_whatever_the_hint():
    """Search runs on the call the graph was traced with, at its sizes; a
    stated hint is the profiling size only for a graph compiled without a
    call."""
    rows = _spec_symbol(min=8, max=32, optimization_hint=20)
    with traced_sizes({rows.node.expr: 12}):
        assert profile_value(rows) == 12
        assert profile_value(rows * 2 + 1) == 25
    assert profile_value(rows) == 20
