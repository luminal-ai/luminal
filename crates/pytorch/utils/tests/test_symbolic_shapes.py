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


def test_a_slice_past_its_axis_is_refused_when_called_without_dynamo(device):
    """The slice keeps `n` elements because Dynamo's guard holds `n <= s` on
    every call Dynamo lets through. A compiled graph can also be called
    without Dynamo (by a host that compiles graphs it traced, or loaded in
    another process), so the program checks the bound itself: a call with
    more rows than slots is refused rather than read past the slots."""
    import importlib

    from backend_test_utils import selected_backend

    def look_up(slots, rows, table):
        return table[slots[: rows.shape[0]]] + rows

    kept = {}

    def keep(gm, example_inputs):
        kept["gm"] = gm
        kept["placeholders"] = [
            (n.name, n.meta["example_value"])
            for n in gm.graph.nodes
            if n.op == "placeholder"
        ]
        return gm.forward

    table = torch.randn(
        16, 4, generator=torch.Generator().manual_seed(0), device="cpu"
    ).to(device)
    slots = torch.arange(8, device=device)
    rows = torch.randn(
        3, 4, generator=torch.Generator().manual_seed(1), device="cpu"
    ).to(device)
    torch._dynamo.mark_dynamic(slots, 0, min=2, max=16)
    torch._dynamo.mark_dynamic(rows, 0, min=2, max=16)
    torch.compile(look_up, backend=keep, fullgraph=True)(slots, rows, table)
    compiler = importlib.import_module(
        f"luminal_torch_{selected_backend()}_compiler"
    ).Compiler
    fakes = [fake for _, fake in kept["placeholders"]]
    compiled = compiler()(kept["gm"], fakes)

    def call(slots, rows):
        # The graph's arguments by placeholder: Dynamo names a tensor
        # argument `l_<name>_` and a size it lifted by its symbol, and
        # orders them by first use, not by the function's signature.
        tensors = {"l_slots_": slots, "l_rows_": rows, "l_table_": table}
        sizes = {
            str(d): n
            for name, fake in kept["placeholders"]
            if name in tensors
            for d, n in zip(fake.shape, tensors[name].shape)
            if isinstance(d, torch.SymInt)
        }
        args = [
            tensors[name] if name in tensors else sizes[str(fake)]
            for name, fake in kept["placeholders"]
        ]
        out = compiled(*args)
        return out[0] if isinstance(out, (tuple, list)) else out

    with torch.no_grad():
        torch.testing.assert_close(call(slots, rows), look_up(slots, rows, table))
        few_slots = torch.arange(2, device=device)
        with pytest.raises(RuntimeError, match="past the axis"):
            call(few_slots, rows)
