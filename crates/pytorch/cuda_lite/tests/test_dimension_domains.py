"""ShapeVar identity and declared domains through Dynamo, AOT, and CUDA search."""

import pytest
import torch
from backend_test_utils import CompileCounter, compiled_graphs
from luminal_torch_cuda_lite_compiler import Compiler
from torch.fx.experimental.dynamic_spec import ShapesSpec, ShapeVar, TensorSpec

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")


@pytest.fixture(autouse=True)
def reset_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@cuda
@pytest.mark.parametrize("upper", [12, 6000])
def test_compile_preserves_shapespec_bounds_and_shared_symbols(caplog, upper):
    """One root symbol shared by two inputs, one spelled as ``3 * size``:
    the compiled program carries the declared domain, not the hint, and
    serves every extent inside it from one compile."""
    counter = CompileCounter(Compiler())
    graphs = compiled_graphs(caplog)

    def model(x, y):
        return x + y.sum()

    size = ShapeVar("size", min=2, max=upper, optimization_hint=4)
    compiled = torch.compile(
        model,
        backend=counter,
        fullgraph=True,
        isolate_recompiles=True,
        dynamic_shapes=ShapesSpec(
            params={"x": TensorSpec([size]), "y": TensorSpec([3 * size])}
        ),
    )
    for n in (4, 9):
        x, y = torch.randn(n, device="cuda"), torch.randn(3 * n, device="cuda")
        torch.testing.assert_close(compiled(x, y), model(x, y))
    assert counter.count == 1
    assert list(graphs[0]["dimensions"].values()) == [(2, upper)]


@cuda
def test_mark_dynamic_bounds_are_preserved(caplog):
    compiler = Compiler()
    graphs = compiled_graphs(caplog)
    x = torch.randn(4, 3, device="cuda")
    torch._dynamo.mark_dynamic(x, 0, min=2, max=20)
    compiled = torch.compile(lambda x: x.sin(), backend=compiler, fullgraph=True)
    torch.testing.assert_close(compiled(x), x.sin())
    assert list(graphs[0]["dimensions"].values()) == [(2, 20)]
