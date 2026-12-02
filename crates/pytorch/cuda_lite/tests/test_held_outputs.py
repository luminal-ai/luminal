"""The memory of a CUDA call: what it holds once it returns, and the layout
its outputs are written at.

That every call's output is its own live storage, held or released, is a
fact of every backend and is in ``utils/tests/test_held_outputs.py``. These
need the maturin-built extension and a CUDA device; without either they
skip cleanly.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("luminal_torch_cuda_lite_compiler")

import luminal_torch_cuda_lite_compiler  # noqa: E402

# Full float32 on both sides (see conftest), over a three-matmul stack.


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    """Every test compiles the same module classes; without a reset the
    recompile limit on their shared forward is reached and Dynamo falls back
    to eager without calling the backend."""
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


ATOL = 1e-3
RTOL = 1e-3


def _linear_stack():
    """Three matmuls: the cuBLASLt path, whose output the plan writes
    through an escape cell of its own."""
    return (
        torch.nn.Sequential(
            torch.nn.Linear(64, 64),
            torch.nn.Linear(64, 64),
            torch.nn.Linear(64, 64),
        )
        .cuda()
        .eval()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_a_call_holds_no_memory_after_it_returns():
    """A call's scratch memory is taken from torch's allocator and given
    back before the call returns. However many calls ran, what is allocated
    afterwards beyond what was before is the outputs the caller holds, and
    nothing else.

    Held outputs move the addresses the program writes to on every call,
    and that changes nothing."""
    torch.manual_seed(0)
    model = _linear_stack()
    compiled = torch.compile(model, backend=luminal_torch_cuda_lite_compiler.Compiler())
    with torch.no_grad():
        # The first calls compile and load the program.
        for _ in range(3):
            compiled(torch.randn(8, 64, device="cuda"))

        x = torch.randn(8, 64, device="cuda")
        expected = model(x)
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        # Held, so every call writes an address the one before did not.
        held = [compiled(x) for _ in range(8)]
        assert len({tensor.data_ptr() for tensor in held}) == len(held)
        torch.cuda.synchronize()
        allocated_after = torch.cuda.memory_allocated()

    for tensor in held:
        torch.testing.assert_close(tensor, expected, atol=ATOL, rtol=RTOL)
    # torch rounds every block up to 512 bytes.
    outputs = sum(-(-tensor.untyped_storage().nbytes() // 512) * 512 for tensor in held)
    assert allocated_after - allocated_before == outputs, (
        f"{allocated_after - allocated_before} more bytes are allocated after 8 calls "
        f"that hold {outputs} bytes of output"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_elected_layout_mismatch_is_refused_by_name():
    """Eager lays this output out column-major, so the declared layout is
    column-major too. Whether the plan elects that layout is the search's
    answer, not this test's: either the call returns eager's layout, or it
    is refused by name. What it must never do is hand back a tensor whose
    strides are not the ones declared for it."""

    def fn(a, b):
        return (a @ b).t()

    torch.manual_seed(0)
    a = torch.randn(32, 64, device="cuda")
    b = torch.randn(64, 32, device="cuda")
    expected = fn(a, b)
    try:
        got = torch.compile(fn, backend=luminal_torch_cuda_lite_compiler.Compiler())(
            a, b
        )
    except RuntimeError as refusal:
        message = str(refusal)
        assert (
            "returns outputs in eager's layout" in message
            or "no plan writes the bound outputs" in message
        ), message
    else:
        assert got.stride() == expected.stride()
        torch.testing.assert_close(got, expected, atol=ATOL, rtol=RTOL)
