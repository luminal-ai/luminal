"""End-to-end tests for dynamic-shape support through ``torch.compile``.

A test states what is dynamic: ``mark_dynamic`` on the axes that vary, with
``dynamic=False`` for everything else, or ``dynamic=True``. The backend is
expected to recognise Dynamo's SymInt placeholders, carry the symbolic dims
through translation, and reuse one compiled graph across shape changes.

One test covers Dynamo's automatic promotion instead: a host that does not
declare its dynamic dims (vLLM's plain ``torch.compile`` mode) relies on it.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch._dynamo
from backend_test_utils import CompileCounter, resetting_dynamo
from luminal_torch_reference_compiler import Compiler

luminal_backend = Compiler()


def _compile(model, count_holder):
    def wrapper(gm, example_inputs):
        out = luminal_backend(gm, example_inputs)
        count_holder.append(1)
        return out

    return torch.compile(model, backend=wrapper)


def _compile_with_dynamic_true(model, count_holder):
    def wrapper(gm, example_inputs):
        out = luminal_backend(gm, example_inputs)
        count_holder.append(1)
        return out

    return torch.compile(model, backend=wrapper, dynamic=True)


def _compile_with_capture(model, count_holder, capture_holder):
    def wrapper(gm, example_inputs):
        out = luminal_backend(gm, example_inputs)
        count_holder.append(1)
        if "gm" not in capture_holder:
            capture_holder["gm"] = copy.deepcopy(gm).eval()
            capture_holder["example_inputs"] = example_inputs
            capture_holder["compiled_impl"] = out
        return out

    # The marked axes are dynamic; everything else is static.
    return torch.compile(model, backend=wrapper, dynamic=False)


def _first_trace_dynamic_axes(capture_holder):
    """The symbolic axes of each tensor argument of the first graph Dynamo
    traced, read off the graph itself: one set per argument that has any."""
    axes = []
    for node in capture_holder["gm"].graph.nodes:
        value = node.meta.get("example_value")
        if node.op != "placeholder" or not isinstance(value, torch.Tensor):
            continue
        symbolic = {
            axis for axis, size in enumerate(value.shape) if not isinstance(size, int)
        }
        if symbolic:
            axes.append(symbolic)
    return axes


def _assert_single_dynamic_input(dynamic_axes, expected_dims):
    """Exactly one argument is dynamic, on the expected axes."""
    assert dynamic_axes == [set(expected_dims)], (
        f"expected one dynamic input on axes {set(expected_dims)}, got {dynamic_axes}"
    )


@pytest.fixture
def automatic_promotion():
    """Dynamo's automatic promotion, on for the test: a size that changes
    between calls recompiles the frame with that axis symbolic. The
    recompile limit is raised, since the suite's limit of one compile per
    frame trips before the promotion happens."""
    torch._dynamo.reset()
    with (
        torch._dynamo.config.patch(automatic_dynamic_shapes=True, recompile_limit=16),
        resetting_dynamo(),
    ):
        yield


def test_dynamic_seq_via_torch_compile_reuses_compile(
    device: torch.device, automatic_promotion
):
    """Dynamo's automatic promotion, undeclared: a varying seq dim should
    produce two backend invocations total.

    First call: Dynamo emits a static-shape graph (no SymInt placeholders).
    Second call: Dynamo detects the size mismatch and re-traces with the dim
    marked dynamic. From that point on, every subsequent shape variation
    must be served by the same compiled graph — no further backend calls.
    """

    class Mdl(torch.nn.Module):
        def forward(self, x):
            s = x.shape[0]
            return x.reshape(s, -1).sum(-1)

    model = Mdl().to(device)
    counts: list[int] = []
    compiled = _compile(model, counts)

    for shp in [4, 5, 6, 7, 5]:
        x = torch.randn(shp, 8, device=device)
        ref = model(x)
        out = compiled(x)
        assert out.shape == ref.shape, (
            f"shape={shp}: got {out.shape} expected {ref.shape}"
        )
        assert torch.allclose(out, ref, atol=1e-5), (
            f"shape={shp}: max_diff={torch.max(torch.abs(out - ref)).item():.2e}"
        )

    assert len(counts) == 2, (
        f"expected exactly 2 backend invocations (one static, one dynamic), got {len(counts)}"
    )


def test_torch_compile_dynamic_true_single_compile(device: torch.device):
    """`torch.compile(model, backend=luminal_backend, dynamic=True)` works.

    `dynamic=True` skips Dynamo's specialise-then-promote dance and emits a
    fully-symbolic graph from the first call. The luminal backend must
    handle the SymInt placeholders Dynamo passes alongside the tensor
    inputs and reuse a single compiled graph across all shape variations —
    one backend invocation total, in contrast to the 2 we'd see under
    automatic-dynamic mode (which burns a static compile on call 1 before
    promoting to dynamic on call 2).
    """

    class Mdl(torch.nn.Module):
        def forward(self, x):
            s = x.shape[0]
            return x.reshape(s, -1).sum(-1)

    model = Mdl().to(device)
    counts: list[int] = []
    compiled = _compile_with_dynamic_true(model, counts)

    for shp in [4, 5, 6, 7, 5]:
        x = torch.randn(shp, 8, device=device)
        ref = model(x)
        out = compiled(x)
        assert out.shape == ref.shape
        assert torch.allclose(out, ref, atol=1e-5)

    assert len(counts) == 1, (
        f"dynamic=True should produce a single backend invocation, got {len(counts)}"
    )


def test_mark_dynamic_seq_via_torch_compile_starts_dynamic(device: torch.device):
    """Explicit `mark_dynamic` should skip the static-then-promote compile dance."""

    class Mdl(torch.nn.Module):
        def forward(self, x):
            return (x.sin() + x.square()).sum(-1)

    with resetting_dynamo():
        model = Mdl().eval().to(device)
        counts: list[int] = []
        capture: dict[str, object] = {}
        compiled = _compile_with_capture(model, counts, capture)

        first = torch.randn(2, 4, device=device)
        torch._dynamo.mark_dynamic(first, 1, min=2, max=16)

        inputs = {
            4: first,
            6: torch.randn(2, 6, device=device),
            9: torch.randn(2, 9, device=device),
        }

        for seq_len, x in inputs.items():
            ref = model(x)
            out = compiled(x)
            assert out.shape == ref.shape == (2,), (
                f"seq_len={seq_len}: got {out.shape}, expected {ref.shape}"
            )
            assert torch.allclose(out, ref, atol=1e-5), (
                f"seq_len={seq_len}: max_diff={torch.max(torch.abs(out - ref)).item():.2e}"
            )

        _assert_single_dynamic_input(_first_trace_dynamic_axes(capture), {1})

        assert len(counts) == 1, (
            "Explicit mark_dynamic should produce one dynamic backend trace from the start, "
            f"got {len(counts)} backend invocations"
        )


def test_mark_dynamic_seq_with_lifted_weights_single_compile(device: torch.device):
    """Lifted parameters should compose with an explicitly dynamic token axis."""

    class Mdl(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(128, 16)
            self.proj = torch.nn.Linear(16, 8)

        def forward(self, input_ids):
            return self.proj(self.embed(input_ids)).sum(-1)

    with resetting_dynamo():
        model = Mdl().eval().to(device)
        counts: list[int] = []
        capture: dict[str, object] = {}
        compiled = _compile_with_capture(model, counts, capture)

        first = torch.tensor([[1, 2, 3, 4]], device=device)
        torch._dynamo.mark_dynamic(first, 1, min=2, max=32)

        inputs = {
            4: first,
            6: torch.arange(1, 7, device=device).unsqueeze(0),
            9: torch.arange(1, 10, device=device).unsqueeze(0),
        }

        with torch.no_grad():
            for seq_len, input_ids in inputs.items():
                ref = model(input_ids)
                out = compiled(input_ids)
                assert out.shape == ref.shape == (1, seq_len), (
                    f"seq_len={seq_len}: got {out.shape}, expected {ref.shape}"
                )
                assert torch.allclose(out, ref, atol=1e-5), (
                    "seq_len="
                    f"{seq_len}: max_diff={torch.max(torch.abs(out - ref)).item():.2e}"
                )

        _assert_single_dynamic_input(_first_trace_dynamic_axes(capture), {1})

        assert len(counts) == 1, (
            "Explicit mark_dynamic should avoid a second compile for lifted-weight models, "
            f"got {len(counts)} backend invocations"
        )


def test_mark_dynamic_seq_preserves_affine_output_shape(device: torch.device):
    """Output-shape expressions like `2 * seq` should stay dynamic from call 1."""

    class Mdl(torch.nn.Module):
        def forward(self, x):
            return torch.cat([x, x], dim=1)

    with resetting_dynamo():
        model = Mdl().eval().to(device)
        counts: list[int] = []
        capture: dict[str, object] = {}
        compiled = _compile_with_capture(model, counts, capture)

        first = torch.randn(2, 4, 3, device=device)
        torch._dynamo.mark_dynamic(first, 1, min=2, max=16)

        inputs = {
            4: first,
            5: torch.randn(2, 5, 3, device=device),
            7: torch.randn(2, 7, 3, device=device),
        }

        for seq_len, x in inputs.items():
            ref = model(x)
            out = compiled(x)
            assert out.shape == ref.shape == (2, 2 * seq_len, 3), (
                f"seq_len={seq_len}: got {out.shape}, expected {ref.shape}"
            )
            assert torch.allclose(out, ref, atol=1e-5), (
                f"seq_len={seq_len}: max_diff={torch.max(torch.abs(out - ref)).item():.2e}"
            )

        _assert_single_dynamic_input(_first_trace_dynamic_axes(capture), {1})

        assert len(counts) == 1, (
            "Explicit mark_dynamic should keep affine output-shape models on one compile, "
            f"got {len(counts)} backend invocations"
        )


def test_mark_dynamic_two_dim_via_torch_compile_starts_dynamic(device: torch.device):
    """Marking both batch and seq dynamic should still compile only once."""

    class Mdl(torch.nn.Module):
        def forward(self, x):
            return x.mean(-1)

    with resetting_dynamo():
        model = Mdl().eval().to(device)
        counts: list[int] = []
        capture: dict[str, object] = {}
        compiled = _compile_with_capture(model, counts, capture)

        first = torch.randn(2, 8, 4, device=device)
        torch._dynamo.mark_dynamic(first, 0, min=1, max=8)
        torch._dynamo.mark_dynamic(first, 1, min=2, max=16)

        inputs = {
            (2, 8): first,
            (3, 9): torch.randn(3, 9, 4, device=device),
            (5, 11): torch.randn(5, 11, 4, device=device),
        }

        for shape, x in inputs.items():
            ref = model(x)
            out = compiled(x)
            assert out.shape == ref.shape == shape, (
                f"shape={shape}: got {out.shape}, expected {ref.shape}"
            )
            assert torch.allclose(out, ref, atol=1e-5), (
                f"shape={shape}: max_diff={torch.max(torch.abs(out - ref)).item():.2e}"
            )

        _assert_single_dynamic_input(_first_trace_dynamic_axes(capture), {0, 1})

        assert len(counts) == 1, (
            "Explicitly marked batch+seq dims should compile once from the first call, "
            f"got {len(counts)} backend invocations"
        )


@pytest.mark.parametrize("bounded", [False, True])
def test_compiler_explicit_dynamic_float_input(device, bounded):
    from luminal_torch_reference_compiler import Compiler

    class Model(torch.nn.Module):
        def forward(self, x):
            return (x * 2.0).sum(-1)

    model = Model().eval().to(device)
    example = torch.randn(4, 8, device=device)
    torch._dynamo.mark_dynamic(example, 0, **({"min": 2, "max": 64} if bounded else {}))
    counter = CompileCounter(Compiler())
    compiled = torch.compile(model, backend=counter, fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(example), model(example))
    count = counter.count
    for rows in (3, 5, 16):
        x = torch.randn(rows, 8, device=device)
        torch.testing.assert_close(compiled(x), model(x))
    assert counter.count == count
