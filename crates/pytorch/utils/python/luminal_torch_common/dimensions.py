"""The size a compile profiles each symbolic dimension at."""

import contextlib
import contextvars
from collections.abc import Mapping

import sympy
import torch
from torch.fx.experimental.symbolic_shapes import optimization_hint

# The size of a dimension that has no hint, before torch clamps it into the
# dimension's range: the smallest size torch does not specialize.
_NO_HINT = 2

# Each symbol's value in the call the graph being compiled was traced with
# (``traced_sizes``).
_TRACED: contextvars.ContextVar = contextvars.ContextVar(
    "luminal_traced_sizes", default=None
)


def sizes_of_call(gm, example_inputs) -> dict:
    """Each dimension symbol's value in the call Dynamo traced ``gm`` with:
    read off the real tensors Dynamo passes the backend, against the fakes
    on ``gm``'s placeholders, which name the symbols. A symbol only an
    expression names (``2*s0``) is not read; nothing is read from fakes."""
    from torch._subclasses.fake_tensor import FakeTensor

    sizes = {}
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    for node, value in zip(placeholders, example_inputs):
        fake = node.meta.get("example_value")
        if not isinstance(fake, torch.Tensor) or not isinstance(value, torch.Tensor):
            continue
        if isinstance(value, FakeTensor) or fake.dim() != value.dim():
            continue
        for dim, size in zip(fake.shape, value.shape):
            if isinstance(dim, torch.SymInt) and isinstance(
                dim.node.expr, sympy.Symbol
            ):
                sizes[dim.node.expr] = int(size)
    return sizes


@contextlib.contextmanager
def traced_sizes(sizes: Mapping):
    """Profile at ``sizes`` (symbol to value) for the length of a compile:
    see ``profile_value``."""
    token = _TRACED.set(dict(sizes))
    try:
        yield
    finally:
        _TRACED.reset(token)


def profile_value(value):
    """The concrete size search profiles ``value`` at.

    Search runs every candidate on the call the graph was traced with: its
    sizes, and its values (the reference compiler's stand-ins). So a
    dimension is profiled at the size it had in that call
    (``traced_sizes``). A graph compiled without one, from fakes, is
    profiled at torch's optimization hint: the size the user stated through
    ``ShapeVar(..., optimization_hint=)`` or
    ``torch._dynamo.mark_dynamic(..., hint_override=)``, else the traced
    example's, else the smallest size in the dimension's range from 2 up.

    A size computed from tensor data (an unbacked symbol that is not an
    input) has no size to profile at, and is refused. Symbolic metadata is
    never specialized: only the profiling storage is concrete.
    """
    if not isinstance(value, torch.SymInt):
        return value
    expr = value.node.expr
    traced = _TRACED.get()
    if traced and expr.free_symbols and expr.free_symbols <= traced.keys():
        return int(expr.subs(traced))
    env = value.node.shape_env
    for symbol in expr.free_symbols:
        if symbol not in env.unbacked_inputs and symbol not in env.backed_var_to_val:
            raise TypeError(f"data-dependent dimension {symbol} has no profiling input")
    return optimization_hint(value, fallback=_NO_HINT)
