"""ShapeVar identity and declared domains through Dynamo, AOT, and native search."""

import pytest
import torch
from backend_test_utils import CompileCounter, compiled_graphs
from luminal_torch_reference_compiler import Compiler
from torch.fx.experimental.dynamic_spec import ShapesSpec, ShapeVar, TensorSpec


@pytest.fixture(autouse=True)
def reset():
    torch._dynamo.reset()
    with torch._dynamo.config.patch(recompile_limit=8):
        yield
    torch._dynamo.reset()


def test_shared_shapevar_varies_sizes_without_recompile(caplog):
    s = ShapeVar("s", min=2, max=16, optimization_hint=4)
    counter = CompileCounter(Compiler())
    graphs = compiled_graphs(caplog)

    def model(x, y):
        return y @ x

    compiled = torch.compile(
        model,
        backend=counter,
        fullgraph=True,
        dynamic_shapes=ShapesSpec(
            params={"x": TensorSpec([s, s]), "y": TensorSpec([3, s])}
        ),
    )
    for size in (4, 12, 8, 9, 2, 16, 5):
        x, y = torch.randn(size, size), torch.randn(3, size)
        torch.testing.assert_close(compiled(x, y), model(x, y))
    assert counter.count == 1
    assert list(graphs[0]["dimensions"].values()) == [(2, 16)]
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        compiled(torch.randn(4, 5), torch.randn(3, 4))
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        compiled(torch.randn(17, 17), torch.randn(3, 17))


def test_same_name_shapevars_are_independent(caplog):
    a = ShapeVar("s", min=2, max=12, optimization_hint=3)
    b = ShapeVar("s", min=2, max=12, optimization_hint=5)
    counter = CompileCounter(Compiler())
    graphs = compiled_graphs(caplog)
    compiled = torch.compile(
        lambda x: x.sin(),
        backend=counter,
        fullgraph=True,
        dynamic_shapes=ShapesSpec(params={"x": TensorSpec([a, b])}),
    )
    for shape in ((3, 5), (7, 9)):
        x = torch.randn(shape)
        torch.testing.assert_close(compiled(x), x.sin())
    assert counter.count == 1
    assert list(graphs[0]["dimensions"].values()) == [(2, 12), (2, 12)]


def test_default_uses_pytorch_bounds_above_old_limit(caplog):
    s = ShapeVar("large", min=2, max=6000, optimization_hint=8)
    counter = CompileCounter(Compiler())
    graphs = compiled_graphs(caplog)
    compiled = torch.compile(
        lambda x: x.sin(),
        backend=counter,
        fullgraph=True,
        dynamic_shapes=ShapesSpec(params={"x": TensorSpec([s])}),
    )
    for size in (8, 5000):
        x = torch.randn(size)
        torch.testing.assert_close(compiled(x), x.sin())
    assert counter.count == 1
    assert list(graphs[0]["dimensions"].values()) == [(2, 6000)]


def test_mark_dynamic_bounds_are_preserved(caplog):
    compiler = Compiler()
    graphs = compiled_graphs(caplog)
    x = torch.randn(4, 3)
    torch._dynamo.mark_dynamic(x, 0, min=2, max=20)
    compiled = torch.compile(lambda x: x.sin(), backend=compiler, fullgraph=True)
    torch.testing.assert_close(compiled(x), x.sin())
    assert list(graphs[0]["dimensions"].values()) == [(2, 20)]


def test_backward_preserves_shapevar_bounds(caplog):
    s = ShapeVar("s", min=2, max=12, optimization_hint=4)
    compiler = Compiler()
    graphs = compiled_graphs(caplog)
    compiled = torch.compile(
        lambda x: x.square().sum(),
        backend=compiler,
        fullgraph=True,
        dynamic_shapes=ShapesSpec(params={"x": TensorSpec([s])}),
    )
    for size in (4, 9):
        x = torch.randn(size, requires_grad=True)
        compiled(x).backward()
        torch.testing.assert_close(x.grad, 2 * x.detach())
    assert {g["phase"] for g in graphs} == {"forward", "backward"}
    assert all(list(g["dimensions"].values()) == [(2, 12)] for g in graphs)


def test_whisper_shapespec_mask():
    seq = ShapeVar("seq", min=2, max=448, optimization_hint=2)
    counter = CompileCounter(Compiler())

    def model(tokens):
        size = tokens.shape[0]
        return torch.triu(torch.full((size, size), -1e10), diagonal=1)

    compiled = torch.compile(
        model,
        backend=counter,
        fullgraph=True,
        dynamic_shapes=ShapesSpec(params={"tokens": TensorSpec([seq])}),
    )
    for size in (2, 3, 33, 7):
        tokens = torch.zeros(size, dtype=torch.int64)
        torch.testing.assert_close(compiled(tokens), model(tokens))
    assert counter.count == 1


def test_shapevar_without_hint_and_zero_one():
    s = ShapeVar("s", min=0, max=8)
    counter = CompileCounter(Compiler())
    compiled = torch.compile(
        lambda x: x.sin(),
        backend=counter,
        fullgraph=True,
        dynamic_shapes=ShapesSpec(params={"x": TensorSpec([s])}),
    )
    for size in (4, 0, 1, 8):
        x = torch.randn(size)
        torch.testing.assert_close(compiled(x), x.sin())
    assert counter.count == 1


def test_derived_shapevar_preserves_root_bounds():
    s = ShapeVar("s", min=2, max=12, optimization_hint=3)
    counter = CompileCounter(Compiler())

    def model(x, y):
        return y + x.sum()

    compiled = torch.compile(
        model,
        backend=counter,
        fullgraph=True,
        dynamic_shapes=ShapesSpec(
            params={"x": TensorSpec([s]), "y": TensorSpec([3 * s])}
        ),
    )
    for size in (3, 9, 5):
        x, y = torch.randn(size), torch.randn(3 * size)
        torch.testing.assert_close(compiled(x, y), model(x, y))
    assert counter.count == 1


def test_application_dispatches_independently_bounded_callables(caplog):
    def model(x):
        return x.sin() + x

    graphs = compiled_graphs(caplog)
    entries = []
    for lo, hi, hint, budget in [(2, 4, 3, 1024), (8, 12, 9, 2048)]:
        size = ShapeVar("s", min=lo, max=hi, optimization_hint=hint)
        counter = CompileCounter(Compiler(memory_budget_bytes=budget))
        compiled = torch.compile(
            model,
            backend=counter,
            fullgraph=True,
            isolate_recompiles=True,
            dynamic_shapes=ShapesSpec(params={"x": TensorSpec([size])}),
        )
        entries.append((lo, hi, counter, compiled))

    def dispatch(x):
        for lo, hi, _, compiled in entries:
            if lo <= x.numel() <= hi:
                return compiled(x)
        raise ValueError("no application bucket covers input")

    for n in (3, 9, 2, 12, 4, 8, 3):
        x = torch.randn(n)
        torch.testing.assert_close(dispatch(x), model(x))
    # Each callable compiled its one graph on its first dispatch, in the
    # order of ``entries``.
    for (lo, hi, counter, _), graph in zip(entries, graphs, strict=True):
        assert counter.count == 1
        assert list(graph["dimensions"].values()) == [(lo, hi)]
    with pytest.raises(ValueError, match="no application bucket"):
        dispatch(torch.ones(6))


def test_broad_domain_uses_small_profile_and_checks_live_budget(caplog):
    size = ShapeVar("s", min=2, max=100000000, optimization_hint=2)
    counter = CompileCounter(Compiler(memory_budget_bytes=1024))
    graphs = compiled_graphs(caplog)
    compiled = torch.compile(
        lambda x: x.sin(),
        backend=counter,
        fullgraph=True,
        dynamic_shapes=ShapesSpec(params={"x": TensorSpec([size])}),
    )
    x = torch.ones(2)
    torch.testing.assert_close(compiled(x), x.sin())
    assert list(graphs[0]["dimensions"].values()) == [(2, 100000000)]
    with pytest.raises(RuntimeError, match="budget"):
        compiled(torch.ones(400))
    assert counter.count == 1
