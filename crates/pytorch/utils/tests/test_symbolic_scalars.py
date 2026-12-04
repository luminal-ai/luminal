"""Symbolic integers and bools as operator arguments and as values.

torch hands a backend an integer that changes between calls as a ``SymInt``:
a dynamic tensor dimension, or a Python ``int`` argument declared dynamic.
Arithmetic on one stays symbolic (``n * n``, ``-n // 2``, ``(n - 7) % 4``),
and a comparison of one is a ``SymBool`` (``n > 3``). A program may use any of
these wherever it could use a Python number: as a count or an amount
(``repeat``, ``pad``, ``roll``, ``full``, ``topk``), or as a value in tensor
arithmetic.

Each case runs both ways the integer can arrive, on one compiled graph, and is
compared with eager at several values. torch's integer semantics are the
reference: ``//`` floors and ``%`` takes the divisor's sign, where the
recorder's own division and remainder truncate.

The integer reaches the compiled program as an argument of its own, an
integer slot, and its value defines its symbol. No tensor has to carry it.
"""

import importlib

import pytest
import torch
import torch.nn.functional as F
from backend_test_utils import CompileCounter, selected_backend
from torch.fx.experimental.dynamic_spec import IntVar, ShapesSpec, ShapeVar, TensorSpec

# The integer's declared range, and the values each case is called with. The
# range is bounded so the CUDA runtime can budget its arena.
LOW, HIGH = 1, 6
VALUES = (2, 3, 5, 1, 6)

# torch computes a float from a symbolic integer, and a tensor from a symbolic
# bool, as 0-d CPU tensors, also inside a CUDA graph. A translated program
# lives on one device, so the CUDA backend refuses these until the IR records
# where a tensor lives.
CASES = {
    # ---- a symbolic integer as a count or an amount
    "repeat": lambda t, n: t.repeat(n, 1),
    "repeat_with_a_new_axis": lambda t, n: t.repeat(n, 1, 2),
    "tile": lambda t, n: t.tile((n, 1)),
    "pad": lambda t, n: F.pad(t, (0, n)),
    "pad_two_axes": lambda t, n: F.pad(t, (n, 1, 0, n), value=2.0),
    "roll": lambda t, n: t.roll(n, 0),
    "full_fill": lambda t, n: t + torch.full((2, 3), n, device=t.device)[0],
    "masked_fill": lambda t, n: t.masked_fill(t > 0, n),
    # The sorted axis has 8 entries, so every n in the range is a legal k.
    "topk_values": lambda t, n: torch.cat((t, t + 0.5)).topk(n, dim=0).values,
    "topk_indices": lambda t, n: torch.cat((t, t + 0.5)).topk(n, dim=0).indices,
    "topk_smallest": lambda t, n: (
        torch.cat((t, t + 0.5)).topk(n, dim=0, largest=False).values
    ),
    # ---- torch's integer arithmetic on a symbolic integer, used as a value
    "square": lambda t, n: t * (n * n),
    "floor_division_of_a_negative": lambda t, n: t * (-n // 2),
    "floor_division_of_a_difference": lambda t, n: t * ((n - 7) // 2),
    "modulo_of_a_negative": lambda t, n: t * ((n - 7) % 4),
    "modulo_of_a_negated_symbol": lambda t, n: t * ((4 - n) % 4),
    # ---- a symbolic bool as a value
    "greater_than": lambda t, n: t * (n > 3),
    "equal_and_not_equal": lambda t, n: t * (n == 3) + (n != 2),
    "at_most": lambda t, n: t + (n <= 3),
}

# torch computes these as a 0-d CPU tensor inside the graph, which the
# program computes on its own device (LUM-1336).
HOST_SCALAR_CASES = {
    "bool_tensor": lambda t, n: torch.where(
        torch.tensor(n > 3, device=t.device), t, -t
    ),
    "float_from_an_integer": lambda t, n: t * (n / 2.0),
}

ALL_CASES = {**CASES, **HOST_SCALAR_CASES}


def _compiler():
    return importlib.import_module(
        f"luminal_torch_{selected_backend()}_compiler"
    ).Compiler()


def _case_params():
    return [pytest.param(name, id=name) for name in sorted(ALL_CASES)]


def _assert_matches_eager(got, want, context):
    assert got.dtype == want.dtype, f"{context}: dtype {got.dtype} vs {want.dtype}"
    assert tuple(got.shape) == tuple(want.shape), (
        f"{context}: shape {tuple(got.shape)} vs {tuple(want.shape)}"
    )
    torch.testing.assert_close(got, want, msg=lambda text: f"{context}: {text}")


def _program_and_calls(fn, source, device):
    """The compiled program, its dynamic spec, and its calls, with the
    integer read off a tensor dimension or passed as a Python int."""
    torch.manual_seed(0)
    x = torch.randn(4, 3, device=device)
    if source == "tensor_dim":

        def program(t, u):
            return fn(t, u.shape[0])

        size = ShapeVar("n", min=LOW, max=HIGH, optimization_hint=2)
        spec = ShapesSpec(params={"u": TensorSpec([size])})
        calls = [(x, torch.zeros(n, device=device)) for n in VALUES]
    else:

        def program(t, n):
            return fn(t, n)

        spec = ShapesSpec(params={"n": IntVar("n", min=LOW, max=HIGH)})
        calls = [(x, n) for n in VALUES]
    return program, spec, calls


@pytest.mark.parametrize("source", ["tensor_dim", "int_arg"])
@pytest.mark.parametrize("name", _case_params())
def test_symbolic_scalar_matches_eager(device, name, source):
    program, spec, calls = _program_and_calls(ALL_CASES[name], source, device)
    counter = CompileCounter(_compiler())
    compiled = torch.compile(program, backend=counter, dynamic_shapes=spec)
    for args in calls:
        value = args[1] if isinstance(args[1], int) else args[1].shape[0]
        _assert_matches_eager(compiled(*args), program(*args), f"{name} at n={value}")
    assert counter.count == 1, (
        f"{name}: every value should run on the one dynamic graph, "
        f"compiled {counter.count}"
    )


def test_a_symbolic_pad_that_may_crop_matches_eager(device):
    """torch crops by a negative pad. A symbolic amount the declared range
    lets go negative pads where it is positive and crops where it is
    negative, on one compiled graph, as eager does."""

    def program(t, u):
        return F.pad(t, (0, u.shape[0] - 3))

    size = ShapeVar("n", min=LOW, max=HIGH, optimization_hint=4)
    counter = CompileCounter(_compiler())
    compiled = torch.compile(
        program,
        backend=counter,
        dynamic_shapes=ShapesSpec(params={"u": TensorSpec([size])}),
    )
    t = torch.randn(4, 3, device=device)
    for n in range(LOW, HIGH + 1):
        u = torch.zeros(n, device=device)
        _assert_matches_eager(compiled(t, u), program(t, u), f"n={n}")
    assert counter.count == 1, f"compiled {counter.count} graphs"


def test_a_symbolic_topk_k_is_checked_on_each_call(device):
    """torch refuses a ``k`` larger than the axis. Here ``k`` is half of one
    dynamic size and the axis is another, so no dimension range relates
    them: torch asserts it in the program, and each call is checked. A call
    torch accepts matches eager; one it refuses is refused."""

    def program(t, u):
        return t.topk(u.shape[0] // 2, dim=0).values

    rows = ShapeVar("rows", min=2, max=8, optimization_hint=4)
    size = ShapeVar("n", min=2, max=12, optimization_hint=4)
    compiled = torch.compile(
        program,
        backend=_compiler(),
        dynamic_shapes=ShapesSpec(
            params={"t": TensorSpec([rows, 3]), "u": TensorSpec([size])}
        ),
    )
    for rows_value, n in [(4, 4), (4, 8), (8, 12), (2, 4)]:
        t = torch.randn(rows_value, 3, device=device)
        u = torch.zeros(n, device=device)
        _assert_matches_eager(
            compiled(t, u), program(t, u), f"rows={rows_value}, n={n}"
        )
    t, u = torch.randn(2, 3, device=device), torch.zeros(12, device=device)
    with pytest.raises(RuntimeError):
        program(t, u)
    with pytest.raises(Exception, match="Runtime assertion failed"):
        compiled(t, u)


def test_an_integer_argument_is_bound_by_value(device):
    """torch hands a backend one value per graph placeholder, and a changing
    ``int`` is a placeholder of its own. Each call's value binds the
    program's symbol: every value runs on one compiled graph and matches
    eager."""
    program, spec, calls = _program_and_calls(CASES["square"], "int_arg", device)
    counter = CompileCounter(_compiler())
    compiled = torch.compile(program, backend=counter, dynamic_shapes=spec)
    for args in calls:
        _assert_matches_eager(compiled(*args), program(*args), f"n={args[1]}")
    assert counter.count == 1, f"compiled {counter.count} graphs"


def test_a_program_whose_only_argument_is_an_integer_matches_eager(device):
    """A graph may read no tensor argument at all. Its integer still binds,
    and its declared range still bounds the program's sizes."""

    def program(n):
        return torch.full((n, 3), 1.5, device=device) + n

    counter = CompileCounter(_compiler())
    compiled = torch.compile(
        program,
        backend=counter,
        dynamic_shapes=ShapesSpec(params={"n": IntVar("n", min=LOW, max=HIGH)}),
    )
    for n in VALUES:
        _assert_matches_eager(compiled(n), program(n), f"n={n}")
    assert counter.count == 1, f"compiled {counter.count} graphs"


def test_a_negative_integer_argument_is_refused_by_name(device):
    """torch makes a changing ``int`` symbolic with no lower bound, and
    binding it adds no guard of our own: a negative value reaches the
    compiled graph. A symbol's value is unsigned in the runtimes today, so
    that call is refused by the argument's name rather than wrapped."""

    def program(t, n):
        return t * n + n

    torch.manual_seed(0)
    x = torch.randn(4, 3, device=device)
    counter = CompileCounter(_compiler())
    # Only Dynamo's automatic promotion makes an ``int`` symbolic with no
    # lower bound: a ``ShapesSpec`` ``IntVar`` is guarded nonnegative, so a
    # negative value never reaches the graph that way. The promotion (the
    # second value recompiles the frame with a symbolic integer) is pinned on
    # here rather than left to the global setting.
    with torch._dynamo.config.patch(automatic_dynamic_shapes=True, recompile_limit=4):
        compiled = torch.compile(program, backend=counter)
        for n in (3, 4, 5):
            _assert_matches_eager(compiled(x, n), program(x, n), f"n={n}")
        compiles = counter.count
        with pytest.raises(RuntimeError, match=r"is -4.*unsigned.*LUM-1337"):
            compiled(x, -4)
        assert counter.count == compiles, (
            "the negative value reached the graph compiled for a symbolic "
            "integer; no guard of ours sent it to a recompile"
        )


def test_a_runtime_check_the_user_wrote_is_enforced(device, monkeypatch):
    """``torch._check`` on a symbolic size is not a guard: torch asserts it
    inside the graph it hands the backend, and expects the backend to raise
    when a call breaks it. The compiled program evaluates it at each call,
    and the runtime's ``Code.runtime_assertions`` switches it off."""

    def program(t):
        torch._check(t.shape[0] != 5)
        return t * 2

    size = ShapeVar("n", min=2, max=8, optimization_hint=4)
    compiled = torch.compile(
        program,
        backend=_compiler(),
        dynamic_shapes=ShapesSpec(params={"t": TensorSpec([size, 3])}),
    )
    torch.manual_seed(0)
    for n in (4, 7):
        t = torch.randn(n, 3, device=device)
        _assert_matches_eager(compiled(t), program(t), f"n={n}")

    broken = torch.randn(5, 3, device=device)
    with pytest.raises(
        RuntimeError, match=r"Runtime assertion failed for expression Ne\(u0, 5\)"
    ):
        compiled(broken)

    # The checks are separate from binding: switched off, the call runs.
    runtime = importlib.import_module(f"luminal_torch_{selected_backend()}_runtime")
    monkeypatch.setattr(runtime.Code, "runtime_assertions", False)
    _assert_matches_eager(compiled(broken), broken * 2, "unchecked n=5")
