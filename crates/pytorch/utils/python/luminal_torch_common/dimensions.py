"""The size a compile profiles each symbolic dimension at."""

import torch
from torch.fx.experimental.symbolic_shapes import optimization_hint

# The size of a dimension that has no hint, before torch clamps it into the
# dimension's range: the smallest size torch does not specialize.
_NO_HINT = 2


def profile_value(value):
    """The concrete size search profiles ``value`` at: torch's optimization
    hint for it.

    That is the size the user stated for the dimension, through
    ``ShapeVar(..., optimization_hint=)`` or ``torch._dynamo.mark_dynamic(...,
    hint_override=)``, or else the size the traced example had. A dimension
    with neither is profiled at the smallest size in its range from 2 up.
    Search times its candidate plans at this size, so a stated hint should
    be the size the program mostly runs at.

    A size computed from tensor data (an unbacked symbol that is not an
    input) has no size to profile at, and is refused. Symbolic metadata is
    never specialized: only the profiling storage is concrete.
    """
    if not isinstance(value, torch.SymInt):
        return value
    env = value.node.shape_env
    for symbol in value.node.expr.free_symbols:
        if symbol not in env.unbacked_inputs and symbol not in env.backed_var_to_val:
            raise TypeError(f"data-dependent dimension {symbol} has no profiling input")
    return optimization_hint(value, fallback=_NO_HINT)
