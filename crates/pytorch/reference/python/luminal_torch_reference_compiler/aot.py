"""AOTAutograd integration for local CPU programs.

AOTAutograd owns differentiation and hands this adapter one functional ATen
graph per phase: forward, backward, or inference. Each graph compiles whole
through PT2 translation, egglog search, and ReferenceRuntime; there is no
eager fallback for local computation. Symbolic CPU shapes are retained through
compilation and bound at execution: from the call's tensor shapes, and from a
symbolic integer argument by its value.

A graph that communicates (an SPMD program; a DTensor program's AOT graphs hold
PyTorch's functional collectives) compiles with its collectives: they are part
of the program, which runs them on the caller's process groups. Such a graph
is compiled without profiling, so that every rank selects the same plan.
"""

import json
from functools import partial

import torch
from luminal_torch_common import logs
from luminal_torch_common.aot_graph import (
    call_values,
    compiling_call,
    compiling_serializable,
    saveable,
    prepare_local_graph,
)
from luminal_torch_common.dimensions import profile_value
from luminal_torch_common.graph_prep import _aot_decomposition_table
from luminal_torch_reference_runtime import Code, Compiled
from torch._dynamo.backends.common import aot_autograd

from . import _luminal
from .backend import _compile_local_graph

__all__ = ["Code", "Compiled", "ReferenceAOTBackend"]


def _stand_in(value: torch.Tensor, call_value: torch.Tensor | None) -> torch.Tensor:
    """The data the search executes candidates on in place of an argument
    torch describes without data.

    AOTAutograd compiles ahead of the first call, so an argument has a
    shape, strides and a dtype, and no values. The search still executes
    every candidate, and the reference runtime refuses data a program
    does not accept: a read outside a tensor's extent, and a scatter that
    writes one element twice. So the stand-in has to be data the program
    accepts, which only the program's own data is in general: an index
    that scatters must not repeat, one that gathers must stay inside the
    extent it reads.

    So the stand-in is the value the call was traced with (``call_value``,
    from ``call_values``), when there is one of the profiling shape and
    dtype. Otherwise it is made up: integer and boolean tensors, the ones
    that index and select, are zero, which is inside every extent that has
    an element and selects nothing as a mask; a floating-point tensor is
    ones. A made-up index refuses for a program that scatters by it.
    """
    stand_in = torch.empty_strided(
        tuple(profile_value(d) for d in value.shape),
        tuple(profile_value(d) for d in value.stride()),
        dtype=value.dtype,
        device="cpu",
    )
    if _is_traced(stand_in, call_value):
        return stand_in.copy_(call_value.detach())
    indexes_or_selects = not (value.dtype.is_floating_point or value.dtype.is_complex)
    return stand_in.fill_(0 if indexes_or_selects else 1)


def _is_traced(stand_in: torch.Tensor, call_value: torch.Tensor | None) -> bool:
    """Whether ``_stand_in`` took ``call_value`` rather than made data up."""
    return (
        call_value is not None
        and call_value.dtype == stand_in.dtype
        and tuple(call_value.shape) == tuple(stand_in.shape)
    )


def _compile_graph(
    gm,
    inputs,
    phase,
    search_iterations,
    max_intermediate_bytes=None,
    memory_budget_bytes=None,
):
    traced_with = call_values(gm)
    local = prepare_local_graph(
        gm, inputs, device_type="cpu", boundary_plan=_luminal.boundary_plan
    )

    # The output leaves as plain rows: what the code object builds a call's
    # output from.
    leaves = local.leaf_rows()
    if local.computes:
        ops = tuple(str(n.target) for n in gm.graph.nodes if n.op == "call_function")
        # The reference runtime stages input bytes, so compile against real
        # CPU tensors at the profiling shapes, isolated from the surrounding
        # AOT FakeTensor mode.
        from torch._guards import tracing
        from torch._subclasses.fake_tensor import unset_fake_temporarily

        with unset_fake_temporarily(), tracing(None):
            # One example per argument slot. Only what the program reads is
            # staged: a tensor at its profiling shape, an integer at its
            # traced value.
            examples = [
                _stand_in(v, traced)
                if slot.kind == "tensor" and slot.read
                else profile_value(v)
                if slot.symbol is not None
                else None
                for slot, v, traced in zip(
                    local.input_slots, local.example_inputs, traced_with, strict=True
                )
            ]
            # The integer and boolean arguments the search runs on made-up
            # data: their values index and select, so a refusal of every
            # candidate may be the data's rather than the plans'.
            made_up = [
                slot.name
                for slot, v, traced, example in zip(
                    local.input_slots,
                    local.example_inputs,
                    traced_with,
                    examples,
                    strict=True,
                )
                if slot.kind == "tensor"
                and slot.read
                and not (v.dtype.is_floating_point or v.dtype.is_complex)
                and not _is_traced(example, traced)
            ]
            try:
                code, graph, seconds = _compile_local_graph(
                    local.program,
                    examples,
                    leaves,
                    search_iterations=search_iterations,
                    max_intermediate_bytes=max_intermediate_bytes,
                    memory_budget_bytes=memory_budget_bytes,
                )
            except RuntimeError as error:
                if not made_up:
                    raise
                raise RuntimeError(
                    f"{error}\n\nThe search ran {', '.join(made_up)} on made-up data "
                    "(zeros): they have no traced values of the profiling shape, as "
                    "when a graph is compiled from fake tensors or a stated size "
                    "hint differs from the traced size. The refusals above may be "
                    "that data's (a scatter that writes one element twice) rather "
                    "than the plans'. Compiling from a real call, at a hint equal to "
                    "the traced size, profiles on the call's own values."
                ) from error
        logs.compiled_graph("reference", phase, ops, graph.dim_bounds, seconds)
        logs.searched_graph(graph)
    else:
        # Nothing is computed: the graph forwards arguments, sizes and
        # constants, and its code object has no plan.
        code = bytes(
            _luminal.forwarding_code(local.program.program_json(), json.dumps(leaves))
        )
        logs.compiled_graph("reference", phase, (), {}, None)

    # From here on a call needs only the code object. The lowered graph, the
    # translation and the search state are the compiler's, and the code
    # object is torch's: the compiler keeps no reference to it.
    return Code(code)


class ReferenceAOTBackend:
    """Callable torch.compile backend.

    The same compiler handles static/dynamic forward, backward, and
    inference. No local computation falls back to eager PyTorch, and a
    graph's collectives run in the program, on the caller's process groups.
    Each compiled graph
    logs one line under ``TORCH_LOGS=luminal`` (``logs.compiled_graph``).

    Each Dynamo graph comes back as the runtime's ``Compiled``, torch's
    ``SerializableCallable``: its bytes load wherever the runtime package
    imports, without this compiler.
    """

    # The decomposition table AOTAutograd applies while it traces: the
    # translator's own vocabulary. A test that wants every core
    # decomposition applied overrides this on a subclass.
    decompositions = staticmethod(_aot_decomposition_table)

    def __init__(
        self,
        *,
        search_iterations=1,
        max_intermediate_bytes=None,
        memory_budget_bytes=None,
    ):
        self.search_iterations = search_iterations
        self.compile_options = {
            "search_iterations": search_iterations,
            "max_intermediate_bytes": max_intermediate_bytes,
            "memory_budget_bytes": memory_budget_bytes,
        }
        if not isinstance(search_iterations, int) or search_iterations < 1:
            raise ValueError("search_iterations must be a positive integer")
        for name, value in (
            ("max_intermediate_bytes", max_intermediate_bytes),
            ("memory_budget_bytes", memory_budget_bytes),
        ):
            if value is not None and (not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        self._backend = aot_autograd(
            fw_compiler=partial(self._compile, phase="forward"),
            bw_compiler=partial(self._compile, phase="backward"),
            inference_compiler=partial(self._compile, phase="inference"),
            # Decompose once, while AOTAutograd traces: the graph the local
            # compiler receives is already in the translator's vocabulary.
            decompositions=self.decompositions,
            # An input mutation stays in the graph as a trailing ``copy_``
            # and becomes a mutation output the runtime writes in place;
            # AOTAutograd's epilogue then has nothing to copy back.
            keep_inference_input_mutations=True,
        )

    def __call__(self, gm, example_inputs):
        # Compiled as torch's ``aot_compile`` compiles, so that every graph
        # this backend returns can be saved; see ``Compiled``.
        # The call's own values are the data the search runs candidates on
        # (``_stand_in``).
        with (
            compiling_serializable(saveable(example_inputs)),
            compiling_call(gm, example_inputs),
        ):
            return Compiled(self._backend(gm, example_inputs))

    def _compile(self, gm, example_inputs, *, phase):
        return _compile_graph(gm, example_inputs, phase, **self.compile_options)
