"""Translator regressions for inferred reshape extents and shape arithmetic."""

import pytest
import torch
from backend_test_utils import compile_for_test, luminal_backend


@pytest.mark.parametrize("slice_output", [False, True])
def test_symbolic_shape_expressions(slice_output):
    class Model(torch.nn.Module):
        def forward(self, x):
            if slice_output:
                return x[: x.shape[0] // 2] + 1
            return x.reshape(x.shape[0], -1).sum(-1)

    model = Model()
    compiled = compile_for_test(
        model,
        torch.ones(8, 4),
        search_iterations=1,
        dynamic_shapes=({0: torch.export.Dim("rows", min=6, max=24)},),
    )
    for rows in (8, 13, 18):
        x = torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 4)
        (actual,) = compiled(x)
        torch.testing.assert_close(actual, model(x))


def test_unknown_symbolic_expression_does_not_freeze_hint(device, monkeypatch):
    """A dimension written with a sympy function the translator does not
    read must fail translation. Falling back to the size the example call
    happened to have would freeze a dynamic dimension."""
    import importlib
    import json

    from backend_test_utils import (
        luminal_backend,
        record_lowered_graphs,
        selected_backend,
    )
    from torch.fx.experimental.dynamic_spec import ShapesSpec, ShapeVar, TensorSpec

    def model(x):
        return x + 1

    lowered = record_lowered_graphs(monkeypatch)
    rows = ShapeVar("rows", min=6, max=24, optimization_hint=8)
    compiled = torch.compile(
        model,
        backend=luminal_backend,
        dynamic_shapes=ShapesSpec(params={"x": TensorSpec([rows, 4])}),
    )
    x = torch.ones(8, 4, device=device)
    torch.testing.assert_close(compiled(x), model(x))

    # The program as it was handed to the translator, with the dynamic
    # extent rewritten into a function the translator does not know.
    (program,) = lowered
    payload = json.loads(program.program_json())
    changed = False
    for meta in payload["graph_module"]["graph"]["tensor_values"].values():
        for size in meta["sizes"]:
            if "as_expr" in size:
                expression = size["as_expr"]
                expression["expr_str"] = (
                    "UnsupportedShapeFunction(" + expression["expr_str"] + ")"
                )
                changed = True
    assert changed, "the program states no dynamic extent"
    altered = json.dumps(payload).encode()

    native = importlib.import_module(
        f"luminal_torch_{selected_backend()}_compiler._luminal"
    )
    # The CUDA entry also takes the boundary layouts, which translation
    # never reaches here.
    layouts = ([], [], []) if selected_backend() == "cuda_lite" else ()
    with pytest.raises(RuntimeError, match="cannot resolve"):
        native.compile_graph(altered, *layouts)


def test_a_slice_to_a_dynamic_length_meets_tensors_of_that_length(device):
    """`slots[:n]` of an axis of `s` elements keeps `min(s, n)` by PyTorch's
    clamp, and torch records it as `n`: its guards hold `n <= s` on every
    call the program accepts. The slice has to keep `n` elements so it
    meets the `n` rows it indexes with (here a KV-cache style write)."""

    def write(slots, rows, cache):
        cache.index_copy_(0, slots[: rows.shape[0]], rows)
        return cache.sum(0)

    compiled = torch.compile(write, backend=luminal_backend, fullgraph=True)
    for tokens, length in ((3, 8), (5, 9)):
        slots = torch.randperm(
            16, generator=torch.Generator().manual_seed(length), device="cpu"
        )[:length]
        rows = torch.randn(
            tokens, 4, generator=torch.Generator().manual_seed(tokens), device="cpu"
        )
        slots, rows = slots.to(device), rows.to(device)
        torch._dynamo.mark_dynamic(slots, 0, min=2, max=16)
        torch._dynamo.mark_dynamic(rows, 0, min=2, max=16)
        cache = torch.zeros(16, 4, device=device)
        expected_cache = cache.clone()
        expected = write(slots, rows, expected_cache)
        with torch.no_grad():
            torch.testing.assert_close(compiled(slots, rows, cache), expected)
        torch.testing.assert_close(cache, expected_cache)


def test_a_slice_under_a_shapes_spec_meets_tensors_of_its_length(device):
    """With a ``ShapesSpec`` the sizes are unbacked: torch cannot guard
    ``n <= s``, so it records the slice ``slots[:n]`` as ``min(s, n)`` and
    asserts in the graph that this is ``n``. The assertion is a fact the
    translated graph compares dimensions under, so the slice meets the ``n``
    rows it indexes with."""
    from torch.fx.experimental.dynamic_spec import (
        STATIC,
        ShapesSpec,
        ShapeVar,
        TensorSpec,
    )

    def look_up(slots, rows, table):
        return table[slots[: rows.shape[0]]] + rows

    s = ShapeVar("s", min=2, max=16, optimization_hint=8)
    n = ShapeVar("n", min=2, max=16, optimization_hint=3)
    spec = ShapesSpec(
        params={
            "slots": TensorSpec([s]),
            "rows": TensorSpec([n, STATIC]),
            "table": TensorSpec([STATIC, STATIC]),
        }
    )
    compiled = torch.compile(
        look_up, backend=luminal_backend, fullgraph=True, dynamic_shapes=spec
    )
    table = torch.randn(
        16, 4, generator=torch.Generator().manual_seed(0), device="cpu"
    ).to(device)
    for slots_len, tokens in ((8, 3), (9, 5)):
        slots = torch.randperm(
            16, generator=torch.Generator().manual_seed(slots_len), device="cpu"
        )[:slots_len].to(device)
        rows = torch.randn(
            tokens, 4, generator=torch.Generator().manual_seed(tokens), device="cpu"
        ).to(device)
        with torch.no_grad():
            torch.testing.assert_close(
                compiled(slots, rows, table), look_up(slots, rows, table)
            )
