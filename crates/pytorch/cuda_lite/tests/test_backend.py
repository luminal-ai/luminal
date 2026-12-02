"""Smoke tests for the CUDA-lite torch.compile backend.

These need the maturin-built extension and a CUDA device. On a host without a
GPU (or without the extension built) they skip cleanly rather than fail: the
runtime itself builds device-free and is covered by its Rust suites, so a
CUDA-free CI job should not go red over a missing device.
"""

import pytest

torch = pytest.importorskip("torch")
luminal_torch_cuda_lite_compiler = pytest.importorskip(
    "luminal_torch_cuda_lite_compiler"
)

from backend_test_utils import compiled_graphs  # noqa: E402
from torch.fx.experimental.dynamic_spec import (  # noqa: E402
    ShapesSpec,
    ShapeVar,
    TensorSpec,
)


def _bounded_compile(model, shape, parameter="x"):
    return torch.compile(
        model,
        backend=luminal_torch_cuda_lite_compiler.Compiler(),
        dynamic_shapes=ShapesSpec(params={parameter: TensorSpec(shape)}),
        isolate_recompiles=True,
    )


def test_compiler_available():
    assert callable(luminal_torch_cuda_lite_compiler.Compiler())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_linear_roundtrip_repeated_calls():
    """Fresh inputs each call: the scratch arena is allocated and freed
    each time and outputs are separate tensors, so every call must still be
    exact."""
    torch.manual_seed(0)
    model = torch.nn.Linear(16, 8).cuda().eval()
    compiled = torch.compile(model, backend=luminal_torch_cuda_lite_compiler.Compiler())
    with torch.no_grad():
        for _ in range(5):
            x = torch.randn(4, 16, device="cuda")
            torch.testing.assert_close(compiled(x), model(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "LUM-1336: a 0-d CPU tensor argument (a changing Python float, a numpy "
        "scalar) is refused on CUDA; the CUDA boundary binds device memory only"
    ),
)
def test_rank_zero_cpu_scalar_is_staged_at_runtime():
    """A CPU scalar is a legal PyTorch operand of a CUDA tensor. Keep it a
    runtime input and refresh the device mirror rather than specializing its
    example value or handing a host pointer to a kernel."""

    def fn(x, scale):
        return x * scale

    backend_invocations = 0

    def backend(gm, example_inputs):
        nonlocal backend_invocations
        backend_invocations += 1
        return luminal_torch_cuda_lite_compiler.Compiler()(gm, example_inputs)

    x = torch.arange(8, dtype=torch.float64, device="cuda")
    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    for value in (0.25, -3.5):
        # On the CPU by name: a session that also collects utils/tests runs
        # with CUDA as the default device.
        scale = torch.tensor(value, dtype=torch.float64, device="cpu")
        torch.testing.assert_close(compiled(x, scale), fn(x, scale))
    assert backend_invocations == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_dynamic_batch():
    torch.manual_seed(0)
    model = torch.nn.Linear(16, 8).cuda().eval()
    batch = ShapeVar("batch", min=1, max=7, optimization_hint=3)
    compiled = _bounded_compile(model, [batch, 16], "input")
    with torch.no_grad():
        for n in (1, 3, 7, 2):
            x = torch.randn(n, 16, device="cuda")
            torch.testing.assert_close(compiled(x), model(x), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize(
    "activation",
    [torch.nn.ReLU(), torch.nn.GELU()],
    ids=["relu", "gelu"],
)
def test_select_backed_activations(activation):
    """ReLU/GELU lower through the native ternary select op; before it existed
    their graphs dead-ended extraction and the backend refused to compile."""
    torch.manual_seed(0)
    model = (
        torch.nn.Sequential(torch.nn.Linear(16, 32), activation, torch.nn.Linear(32, 8))
        .cuda()
        .eval()
    )
    compiled = _bounded_compile(model, [4, 16], "input")
    with torch.no_grad():
        x = torch.randn(4, 16, device="cuda")
        torch.testing.assert_close(compiled(x), model(x), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize(
    ("dtype", "atol"),
    [
        (torch.float16, 1e-2),
        (torch.bfloat16, 1e-1),
        (torch.float64, 1e-6),
    ],
    ids=["f16", "bf16", "f64"],
)
def test_half_and_double_dtypes(dtype, atol):
    torch.manual_seed(0)
    model = (
        torch.nn.Sequential(
            torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 8)
        )
        .to("cuda", dtype)
        .eval()
    )
    compiled = _bounded_compile(model, [4, 16], "input")
    with torch.no_grad():
        x = torch.randn(4, 16, device="cuda", dtype=dtype)
        got = compiled(x)
        assert got.dtype == dtype
        torch.testing.assert_close(got, model(x), atol=atol, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_repeated_calls_reuse_input_tensors():
    """The same input tensor every call: its buffer is re-addressed on each
    execute, so a stale pointer or a dropped binding shows up as a wrong
    result."""
    torch.manual_seed(0)
    model = torch.nn.Linear(16, 8).cuda().eval()
    compiled = torch.compile(model, backend=luminal_torch_cuda_lite_compiler.Compiler())
    x = torch.randn(4, 16, device="cuda")
    with torch.no_grad():
        for _ in range(5):
            torch.testing.assert_close(compiled(x), model(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_writeback_after_read():
    """WAR: the returned value reads the input's pre-mutation contents, and
    the writeback lands in the caller's own tensor (one buffer, one pointer)."""

    def fn(x):
        y = x * 2
        x.add_(1)
        return y

    torch.manual_seed(0)
    x = torch.randn(4, 8, device="cuda")
    expected_y = x * 2
    expected_x = x + 1
    got = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(x)
    torch.testing.assert_close(got, expected_y)
    torch.testing.assert_close(x, expected_x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_returned_clone_of_a_mutated_value_is_fresh_storage():
    """Eager's contract: `clone` is fresh storage holding the mutated
    value, and the input is mutated in place. The export names two output
    nodes — the writeback and the clone — and each is its own boundary
    row: the writeback on the input's buffer, the clone on a buffer of its
    own. A clone's only content is that storage identity, so it is never
    merged into the row of the value it copies."""

    def fn(x):
        x.add_(1)
        return x.clone()

    torch.manual_seed(0)
    x = torch.randn(4, 8, device="cuda")
    expected = x + 1
    got = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(x)
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(x, expected)
    assert got.data_ptr() != x.data_ptr()
    got.add_(1)
    torch.testing.assert_close(x, expected, msg="the clone is not the input's storage")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_writeback_consumed_downstream():
    """The mutated input is read again after the writeback: the sink and the
    reader are the same storage."""

    def fn(x):
        x.add_(1)
        return x * 2

    torch.manual_seed(0)
    x = torch.randn(4, 8, device="cuda")
    expected_x = x + 1
    expected = expected_x * 2
    got = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(x)
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(x, expected_x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_transposed_input_binds_zero_copy():
    """A transposed input is bound at the strides it has — (1, 8) — never
    copied and never reinterpreted; that the chain is column-major is the
    e-graph's discovery. Eager gives the pointwise output the operand's
    layout too, so generic copy writes that exact injective destination."""

    def fn(x):
        return x * 2 + 1

    torch.manual_seed(0)
    x = torch.randn(8, 4, device="cuda").t()
    assert not x.is_contiguous()
    expected = fn(x)
    got = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(x)
    torch.testing.assert_close(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_output_is_returned_at_eagers_strides():
    """A user-visible output is bound at the strides EAGER gives it and
    allocated at them, so the tensor the caller receives is laid out the way
    the uncompiled program lays it out."""

    def fn(x, y):
        return x * y + 1

    torch.manual_seed(0)
    x = torch.randn(4, 8, device="cuda")
    y = torch.randn(4, 8, device="cuda")
    expected = fn(x, y)
    got = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(x, y)
    assert got.stride() == expected.stride()
    torch.testing.assert_close(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_dynamic_batch_output_is_returned_at_eagers_strides():
    """The output's declared extents are the program's own dimensions, so
    each call allocates at the strides eager gives THAT batch size — one
    compile, every extent in the declared domain."""
    torch.manual_seed(0)
    model = torch.nn.Linear(16, 8).cuda().eval()
    batch = ShapeVar("batch", min=2, max=7, optimization_hint=3)
    compiled = _bounded_compile(model, [batch, 16], "input")
    with torch.no_grad():
        for n in (3, 7):
            x = torch.randn(n, 16, device="cuda")
            expected = model(x)
            got = compiled(x)
            assert got.stride() == expected.stride()
            torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_transposed_output_keeps_eagers_strides():
    """Eager lays this output out the way its operands are laid out, so it
    is column-major, and the output is bound at those exact strides. Generic
    copy writes through that exact injective destination layout."""

    def fn(a, b):
        return a.t() + b.t()

    torch.manual_seed(0)
    a = torch.randn(8, 4, device="cuda")
    b = torch.randn(8, 4, device="cuda")
    expected = fn(a, b)
    got = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(a, b)
    assert got.stride() == expected.stride()
    torch.testing.assert_close(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_writeback_into_transposed_input_uses_its_exact_layout():
    """A writeback is bound at its target's chain — here the transposed
    strides. Generic copy writes through that injective destination, preserving
    both mutation semantics and the caller's physical layout."""

    def fn(x):
        x.add_(1)
        return x * 2

    torch.manual_seed(0)
    x = torch.randn(8, 4, device="cuda").t()
    strides = x.stride()
    expected_x = x + 1
    expected = expected_x * 2
    got = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(x)
    assert x.stride() == strides
    torch.testing.assert_close(x, expected_x)
    torch.testing.assert_close(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_read_only_aliasing_binds_two_buffers_on_one_address():
    """Two boundary tensors on one storage, neither written through, are two
    External buffers carrying one address: a fact about the caller's memory,
    not a hazard. ``x`` and ``x[:]`` are distinct objects, so Dynamo hands the
    backend two placeholders rather than deduplicating them."""

    def fn(a, b):
        return a * b

    torch.manual_seed(0)
    x = torch.randn(4, 8, device="cuda")
    torch.testing.assert_close(
        torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(x, x[:]),
        x * x,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_aliased_inputs_with_a_writeback_match_eager():
    """The hazardous variant: one of the overlapping pair is written back
    into. AOTAutograd resolves the aliasing before the backend sees the
    graph: the program takes the shared storage as ONE input, reads both
    views off it (``as_strided``) and writes the update back once, so there
    is one buffer and the caller sees what eager leaves."""

    def fn(a, b):
        a.add_(1)
        return a * b

    torch.manual_seed(0)
    x = torch.randn(4, 8, device="cuda")
    expected_x = x + 1
    expected = expected_x * expected_x
    got = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(
        x, x[:]
    )
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(x, expected_x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_int32_and_bool_inputs_bind_external():
    """Integer and boolean boundary tensors cross as the caller's own device
    bytes like any other: no host staging, no reinterpretation. A torch
    boolean is already the byte Bool8 reads."""

    def fn(values, mask):
        return torch.where(mask, values * 2, values)

    values = torch.arange(32, device="cuda", dtype=torch.int32).reshape(4, 8)
    mask = (torch.arange(32, device="cuda") % 2 == 0).reshape(4, 8)
    expected = fn(values, mask)
    got = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(
        values, mask
    )
    assert got.dtype == torch.int32
    torch.testing.assert_close(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_transposed_dynamic_batch_input():
    """The transposed input's element stride IS the dynamic batch dimension,
    so the binding states that dimension rather than the number one example
    call had: one compile serves every extent in the domain. Eager's output
    is column-major here, and generic copy writes that destination."""

    def fn(x):
        return x * 2 + 1

    torch.manual_seed(0)
    batch = ShapeVar("batch", min=2, max=7, optimization_hint=3)
    compiled = _bounded_compile(fn, [batch, 16])
    for n in (3, 7, 2):
        x = torch.randn(16, n, device="cuda").t()
        assert not x.is_contiguous()
        torch.testing.assert_close(compiled(x), fn(x), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_permuted_dynamic_view_states_its_size_derived_strides():
    """A permuted view is neither row- nor column-major, and every one of
    its strides is a product of the program's own dimensions: the binding
    states those expressions, so one searched plan serves every extent in
    the domain. Eager's output carries the same injective permuted strides."""

    def fn(x):
        return x * 2 + 1

    torch.manual_seed(0)
    a = ShapeVar("a", min=2, max=4, optimization_hint=3)
    b = ShapeVar("b", min=2, max=6, optimization_hint=5)
    compiled = _bounded_compile(fn, [7, a, b])
    for a, b, c in ((3, 5, 7), (4, 5, 7), (3, 6, 7)):
        x = torch.randn(a, b, c, device="cuda").permute(2, 0, 1)
        assert x.stride() == (1, b * c, c)
        torch.testing.assert_close(compiled(x), fn(x), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_stride_only_symbol_is_refused_by_name():
    """A stride torch cannot derive from the tensor's own sizes becomes a
    fresh export symbol that appears in no size and carries no range
    constraint. The program states no dimension for it, so the binding
    cannot state it either: refused by name rather than frozen at the
    number this call happened to have."""

    def fn(x):
        return x * 2 + 1

    torch.manual_seed(0)
    compiled = torch.compile(
        fn, backend=luminal_torch_cuda_lite_compiler.Compiler(), dynamic=True
    )
    x = torch.randn(16, 6, device="cuda").t()[:, ::2]
    with pytest.raises(Exception, match=r"stride on axis 1.*does not declare"):
        compiled(x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_an_offset_input_is_bound_where_it_lies():
    """A tensor that starts inside its storage is bound at its own first
    element: a binding names that address, whatever the storage offset."""

    def fn(x):
        return x * 2

    torch.manual_seed(0)
    base = torch.randn(5, 8, device="cuda")
    x = base[1:]
    assert x.storage_offset() == 8
    compiled = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())
    torch.testing.assert_close(compiled(x), fn(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_disjoint_views_of_one_storage_are_each_written_in_place():
    """Two layers' KV caches as vLLM allocates them: disjoint views of one
    storage, each at its own offset, each written in place."""

    def write(first, second, slots, rows):
        first.index_copy_(0, slots, rows)
        second.index_copy_(0, slots, rows * 2)
        return first.sum() + second.sum()

    torch.manual_seed(0)
    storage = torch.zeros(2, 16, 4, device="cuda")
    slots = torch.tensor([3, 7, 11], device="cuda")
    rows = torch.randn(3, 4, device="cuda")
    expected_storage = storage.clone()
    expected = write(expected_storage[0], expected_storage[1], slots, rows)
    compiled = torch.compile(write, backend=luminal_torch_cuda_lite_compiler.Compiler())
    with torch.no_grad():
        got = compiled(storage[0], storage[1], slots, rows)
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(storage, expected_storage)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_expanded_input_is_a_broadcast_read_map():
    """A zero stride is a legitimate READ map: every coordinate of the
    broadcast axis reads one element. The expanded input binds as it is."""

    def fn(x, y):
        return x + y

    torch.manual_seed(0)
    x = torch.randn(1, 8, device="cuda").expand(4, 8)
    assert x.stride() == (0, 1)
    y = torch.randn(4, 8, device="cuda")
    torch.testing.assert_close(
        torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(x, y),
        fn(x, y),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_stride_zero_mutation_target_is_refused_as_eager_refuses_it():
    """The same broadcast view as a WRITE target. Eager refuses this
    program outright (a write through a non-injective view), and so does
    functionalization while AOTAutograd traces it, before any boundary is
    declared: the refusal the caller sees is torch's own, by name."""
    from luminal_torch_cuda_lite_compiler.boundary import Strided, boundary_layout

    def fn(t):
        t.add_(1)
        return t * 2

    torch.manual_seed(0)
    x = torch.randn(1, 8, device="cuda").expand(4, 8)
    assert boundary_layout("x", x) == Strided(("Integer(0)", "Integer(1)"))
    with pytest.raises(
        RuntimeError, match="more than one element of the written-to tensor"
    ):
        fn(torch.randn(1, 8, device="cuda").expand(4, 8))
    with pytest.raises(
        Exception, match="more than one element of the written-to tensor"
    ):
        torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_a_parameter_whose_storage_moved_is_read_at_its_new_address():
    """``p.data = p.data.clone()`` changes no metadata Dynamo guards on, so
    the compiled frame is re-entered with the parameter living somewhere
    else. Held tensors are re-addressed every call, so the numbers stay the
    module's."""
    torch.manual_seed(0)
    model = torch.nn.Linear(16, 8).cuda().eval()
    compiled = torch.compile(model, backend=luminal_torch_cuda_lite_compiler.Compiler())
    x = torch.randn(4, 16, device="cuda")
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), model(x))
        model.weight.data = model.weight.data.clone() + 1
        torch.cuda.empty_cache()
        torch.testing.assert_close(compiled(x), model(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_training_round_trip_through_saved_activation_views(caplog):
    """AOTAutograd saves activations for the backward graph as the views
    eager made of them: here a half of a split (a padded row stride at an
    offset) and a transposed tensor. The forward allocates every saved
    activation row-major, reports those strides to AOTAutograd, and the
    backward binds what it was handed. Parity with eager on outputs and on
    every parameter gradient, across two steps, is the whole contract."""
    import copy

    class SplitGate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = torch.nn.Linear(16, 64, bias=False)
            self.out_proj = torch.nn.Linear(32, 16, bias=False)

        def forward(self, x):
            x_part, z = self.in_proj(x).chunk(2, dim=-1)
            x_part = x_part.transpose(1, 2).transpose(1, 2)
            gate = torch.nn.functional.silu(x_part) * torch.nn.functional.silu(z)
            return self.out_proj(gate)

    torch.manual_seed(0)
    eager = SplitGate().cuda()
    model = copy.deepcopy(eager)
    compiler = luminal_torch_cuda_lite_compiler.Compiler()
    graphs = compiled_graphs(caplog)
    compiled = torch.compile(model, backend=compiler)
    for _ in range(2):
        x = torch.randn(2, 64, 16, device="cuda")
        want = eager(x)
        want.square().sum().backward()
        got = compiled(x)
        got.square().sum().backward()
        torch.testing.assert_close(got, want, atol=1e-3, rtol=1e-3)
        for (name, expected), (_, actual) in zip(
            eager.named_parameters(), model.named_parameters()
        ):
            torch.testing.assert_close(
                actual.grad, expected.grad, atol=1e-3, rtol=1e-3, msg=f"grad of {name}"
            )
    assert [graph["phase"] for graph in graphs] == ["forward", "backward"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_a_dimension_with_no_upper_bound_is_refused_by_name():
    """``dynamic=True`` makes a dimension dynamic without declaring a maximum
    for it. The device runs a program in memory planned for the largest sizes
    it was compiled for, so the compile is refused before the search, naming
    the dimensions and how to bound them. The same function with a declared
    maximum compiles and matches eager at several sizes."""

    def scaled(x):
        return x * 2 + 1

    torch._dynamo.reset()
    compiled = torch.compile(
        scaled, backend=luminal_torch_cuda_lite_compiler.Compiler(), dynamic=True
    )
    with pytest.raises(torch._dynamo.exc.BackendCompilerFailed) as refusal:
        compiled(torch.randn(4, 8, device="cuda"))
    message = str(refusal.value)
    assert "no upper bound" in message, message
    assert "ShapeVar(max=" in message, message

    torch._dynamo.reset()
    rows = ShapeVar("rows", min=2, max=16, optimization_hint=4)
    bounded = _bounded_compile(scaled, [rows, 8])
    for size in (4, 9, 2, 16):
        x = torch.randn(size, 8, device="cuda")
        torch.testing.assert_close(bounded(x), scaled(x))
    torch._dynamo.reset()
