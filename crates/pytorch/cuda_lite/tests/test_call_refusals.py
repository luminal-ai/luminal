"""What a CUDA call refuses while it runs: a call that comes back into its
own executable, and a tensor the program cannot bind in place."""

import pickle

import pytest
import torch
from backend_test_utils import keeping_code
from luminal_torch_cuda_lite_compiler import Compiler

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device required"
)


def _compiled(fn, *args, **options):
    compiler = keeping_code(Compiler)()
    compiled = torch.compile(fn, backend=compiler, fullgraph=True, **options)
    with torch.no_grad():
        compiled(*args)
    return compiled, compiler


def test_a_call_that_reenters_its_own_executable_is_refused(monkeypatch):
    """Calls run one at a time, so a call that came back in on its own
    thread could only wait for itself. It is refused by name instead, and
    the call it interrupted finishes.

    A program with no tensor argument asks torch which device is current,
    which is the one place a call runs Python that a caller can replace."""
    from torch.fx.experimental.dynamic_spec import IntVar, ShapesSpec

    def program(n):
        return torch.full((n, 3), 1.5, device="cuda") + n

    compiler = keeping_code(Compiler)()
    compiled = torch.compile(
        program,
        backend=compiler,
        dynamic_shapes=ShapesSpec(params={"n": IntVar("n", min=1, max=6)}),
    )
    compiled(3)
    (code,) = compiler.code_objects
    current_device = torch.cuda.current_device
    refused = []

    def reentering():
        if not refused:
            try:
                code([4])
                refused.append(None)
            except RuntimeError as error:
                refused.append(str(error))
        return current_device()

    monkeypatch.setattr(torch.cuda, "current_device", reentering)
    (out,) = code([4])
    monkeypatch.undo()
    (message,) = refused
    assert message is not None, "the re-entrant call was let in"
    assert "called again from inside its own call" in message, message
    torch.testing.assert_close(out, program(4))


def test_a_tensor_a_call_cannot_bind_is_refused_by_the_runtime():
    """Dynamo guards what a tensor is, not what it shares storage with. The
    runtime binds a tensor where it lies, whatever its storage offset, and
    refuses arguments that share storage while one is written back into, by
    name, with the one refusal class the compiler also raises."""
    from luminal_torch_cuda_lite_compiler.boundary import UnsupportedBoundary
    from luminal_torch_cuda_lite_runtime import BoundaryRefusal

    assert UnsupportedBoundary is BoundaryRefusal
    assert issubclass(BoundaryRefusal, RuntimeError)

    # Dynamo orders a graph's inputs by first use: `x` is read first, so the
    # code object takes (x, y).
    def bump(x, y):
        out = x * 2.0
        y.add_(1.0)
        return out

    x, y = torch.randn(8, device="cuda"), torch.zeros(8, device="cuda")
    _, compiler = _compiled(bump, x, y)
    (code,) = compiler.code_objects

    storage = torch.randn(16, device="cuda")
    y = torch.zeros(8, device="cuda")
    (out,) = code([storage[4:12], y])
    torch.testing.assert_close(out, storage[4:12] * 2.0)
    torch.testing.assert_close(y, torch.ones(8, device="cuda"))
    # Both arguments on one storage while one is written back into.
    with pytest.raises(BoundaryRefusal, match="share device storage"):
        code([storage[:8], storage.as_strided((8,), (1,), 0)])


def test_a_first_call_that_fails_to_load_leaves_the_program_callable():
    """A program is loaded onto its device by its first call, and loading
    can fail there. A failed load leaves the callable as it was: the next
    call loads the program and runs it."""

    def double(x):
        return x * 2.0

    x = torch.randn(8, device="cuda")
    _, compiler = _compiled(double, x)
    # A copy that has never been called, so its first call loads it.
    code = pickle.loads(pickle.dumps(compiler.code_objects[0]))

    with pytest.raises(RuntimeError, match="not a device"):
        code([x.cpu()])
    (out,) = code([x])
    torch.testing.assert_close(out, double(x))
