"""The luminal_cuda_lite torch.compile backend.

The public entry point uses AOTAutograd for inference and training. Its
local compiler lowers each AOTAutograd graph in process
(``luminal_torch_common.aot_graph``, shared by every backend), hands it to
the Rust extension for
translation, declares the boundary, and returns a callable that binds
caller tensors per invocation. Parameters and buffers are AOTAutograd inputs,
bound per call like any other; an input the program mutates is written in
place through a mutation output bound on the input's own storage.
An activation the forward saves for the backward graph is nobody's but
this backend's to read again, so it is allocated row-major, which every
plan can write, and the strides are reported to AOTAutograd, which hands
the backward example inputs at those strides.

DEVICE MODEL: every CUDA boundary tensor is the caller's own device memory.
Its element strides are read once at compile time (``boundary.py``) and
declared to the runtime, which binds it on one buffer id; each call hands
that buffer the tensor's address. PyTorch's rank-zero CPU-scalar operand
exception is preserved by copying that exact scalar into a persistent CUDA
scalar on every call; larger CPU tensors are refused. Which map a chain is — contiguous,
column-major, neither — is discovered in the e-graph, never decided here.
A user-visible output is bound at eager's exact strides — read from the
same fake value the input layouts are read from — and allocated per call
at the byte span the installed plan discloses for it, which exceeds the
tensor's own bytes when the plan elected a view of the escape cell it
writes through. The plan writes that storage in place either way, so the
tensor the caller receives is the one the runtime wrote rather than a copy
of it. Its layout must be the one eager gives it: an output whose elected
strides are not the declared ones is refused by name, because this backend
returns outputs in eager's layout. Nothing is copied to the host and no
layout is reinterpreted. A standalone input whose storage offset is
non-zero is refused by name; a returned alias instead carries its owner
and relative byte offset and is reconstructed as the authored view.
Runtime write aliasing has one spelling: two bindings naming one buffer
id, which is how a writeback and the input it mutates share a pointer.

STREAM AND ARENA: the runtime always launches captured CUDA graphs, which
the legacy default stream cannot host, so it runs on a dedicated
``torch.cuda.Stream`` borrowed through ``use_borrowed_stream`` and ordered
against the caller's stream with ``side.wait_stream(caller)`` before the
launch and ``caller.wait_stream(side)`` after. The intermediate-scratch
arena is PyTorch's, not the runtime's: the wrapper retains one grow-only
``uint8`` tensor per compiled model, records its side-stream use, and passes
its pointer to ``execute``. Repeated calls therefore reuse the searched
program's scratch storage instead of asking the caching allocator to make a
second plan-sized segment available.
"""

from collections.abc import Sequence
from typing import Any

import torch
from luminal_torch_common.aot_graph import (
    LoweredGraph,
    integer_argument,
    tensor_argument,
)
from luminal_torch_common.dimensions import profile_value
from torch._subclasses.fake_tensor import FakeTensor
from torch.export.graph_signature import TensorArgument

from . import _luminal
from .boundary import (
    Binding,
    UnsupportedBoundary,
    boundary_layout,
    boundary_shape,
    buffer_nbytes,
    call_dim_values,
    check_binding,
    complex_component_dtype,
    declared_strides,
    layout_from_spec,
    layout_spec,
    requires_device_staging,
    storage_dtype,
    storage_shape,
    storage_span,
)

# torch._export.serde.schema.ScalarType codes we can round-trip today.
_PT2_TO_TORCH = {
    1: torch.uint8,
    2: torch.int8,
    3: torch.int16,
    4: torch.int32,
    5: torch.int64,
    6: torch.float16,
    7: torch.float32,
    8: torch.float64,
    12: torch.bool,
    13: torch.bfloat16,
    29: torch.float8_e4m3fn,
    30: torch.float8_e5m2,
    31: torch.float8_e4m3fnuz,
    32: torch.float8_e5m2fnuz,
}

# The output specs this backend declares to the runtime: the two kinds an
# AOTAutograd graph has. Anything else is refused by name.
_BOUND_OUTPUT_KINDS = frozenset({"USER_OUTPUT", "USER_INPUT_MUTATION"})


def _torch_dtype(dtype_code: int) -> torch.dtype:
    dtype = _PT2_TO_TORCH.get(dtype_code)
    if dtype is None:
        raise RuntimeError(
            f"luminal_cuda_lite cannot materialize PT2 dtype code {dtype_code}"
        )
    return dtype


def _node_fakes(program: Any) -> dict[str, Any]:
    """The fake example value behind every graph node, by node name.

    It is the program's OWN symbolic metadata — the symbols the translator
    reads out of the program it is handed — so a size or stride stated from
    it names a dimension the runtime knows, at whatever extent a later call
    gives it. One table for both sides of the boundary: an
    output's layout is read from the same metadata an input's is.
    """
    fakes: dict[str, Any] = {}
    for node in program.graph_module.graph.nodes:
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor):
            fakes[node.name] = value
    return fakes


def _boundary_tensors(
    program: Any, example_inputs: Sequence[Any], unread: frozenset
) -> list[tuple[str, str, torch.Tensor, Any]]:
    """(graph input name, kind, tensor, fake example value) for every graph
    input that is storage the program binds, in graph order. An argument
    named in ``unread`` is a tensor no node reads: nothing states it, so
    nothing looks at it. The names are the program's placeholder names,
    which are what the translator reads. The fake carries the program's
    symbolic sizes and strides for an argument; a constant the graph holds
    is a concrete tensor and states itself."""
    fakes = _node_fakes(program)
    rows: list[tuple[str, str, torch.Tensor, Any]] = []
    user_index = 0
    for spec in program.graph_signature.input_specs:
        name = getattr(spec.arg, "name", None)
        kind = spec.kind.name
        if name is None:
            raise UnsupportedBoundary(
                f"graph input {kind.lower()} {spec.target!r} is not a tensor"
            )
        if kind == "USER_INPUT":
            if user_index >= len(example_inputs):
                raise RuntimeError(
                    f"the graph has more arguments than example inputs: {name!r}"
                )
            value = example_inputs[user_index]
            user_index += 1
            # Only a tensor is storage to bind. A symbolic scalar is the
            # expression torch recorded for it, and an integer that is a
            # symbol is bound by value.
            if not isinstance(spec.arg, TensorArgument) or name in unread:
                continue
        elif kind == "CONSTANT_TENSOR":
            if spec.target not in program.constants:
                raise RuntimeError(
                    f"{name}: {spec.target!r} is not among the constants lifted "
                    "from the graph"
                )
            value = program.constants[spec.target]
        else:
            raise UnsupportedBoundary(
                f"{name}: graph inputs of kind {kind.lower()} are not bound by luminal_cuda_lite"
            )
        if not isinstance(value, torch.Tensor):
            raise UnsupportedBoundary(
                f"{name}: graph input {spec.target!r} is not a tensor"
            )
        rows.append(
            (name, kind, value, fakes.get(name) if kind == "USER_INPUT" else None)
        )
    if user_index != len(example_inputs):
        raise RuntimeError(
            f"the graph consumed {user_index} of {len(example_inputs)} example inputs"
        )
    return rows


def _refuse_unbound_outputs(program: Any) -> None:
    """Refuse an output the boundary has no statement for."""
    for spec in program.graph_signature.output_specs:
        kind = spec.kind.name
        if kind in _BOUND_OUTPUT_KINDS:
            continue
        name = getattr(spec.arg, "name", spec.target)
        raise UnsupportedBoundary(
            f"output {name!r}: {kind.lower()} outputs are not declared to the runtime"
        )


def _output_fake(name: str, fakes: dict[str, Any]) -> Any:
    """The traced example value an output's layout and extents are read
    from, refused by name when the program carries none."""
    fake = fakes.get(name)
    if fake is None:
        raise UnsupportedBoundary(
            f"output {name!r} carries no traced example value, so the layout eager "
            "gives it cannot be read"
        )
    return fake


def _output_layout_rows(
    program: Any, dense_names: frozenset = frozenset()
) -> list[tuple[str, str, list[str]]]:
    """One ``(graph name, layout tag, element strides)`` row per graph
    output the caller allocates: the element strides EAGER gives it, read
    from the traced fake value exactly like an input's. An output named in
    ``dense_names`` is declared row-major instead: a value only this
    backend reads again (an activation saved for the backward graph), whose
    layout the forward compiler chooses and reports to AOTAutograd.

    This is a LAYOUT STATEMENT PER NAME, not the output list — which
    outputs a program has, and in which order, is the translation's to say
    (`graph.output_names`). A writeback takes no row: it writes the storage
    of the input it mutates and is bound at that input's layout.
    """
    fakes = _node_fakes(program)
    writebacks = {
        spec.arg.name
        for spec in program.graph_signature.output_specs
        if spec.kind.name == "USER_INPUT_MUTATION"
    }
    # An output that is a view of a boundary tensor is bound on that
    # tensor's storage, as it lies; every other output is allocated fresh,
    # so the offset eager's view had inside an intermediate is not a fact
    # about the storage the caller provides.
    aliased = {name for name, _, _ in _output_alias_rows(program)}
    arguments = {
        spec.arg.name
        for spec in program.graph_signature.input_specs
        if spec.kind.name == "USER_INPUT" and isinstance(spec.arg, TensorArgument)
    }
    rows: list[tuple[str, str, list[str]]] = []
    stated: set[str] = set()
    for spec in program.graph_signature.output_specs:
        if spec.kind.name != "USER_OUTPUT":
            continue
        # Only a tensor the program computes is storage the caller
        # allocates. A leaf that is an argument is the caller's own object,
        # and a symbolic scalar or a literal has no storage.
        if not isinstance(spec.arg, TensorArgument) or spec.arg.name in arguments:
            continue
        name = spec.arg.name
        # One value returned twice is one statement: the same name, at the
        # same layout, stated once.
        if name in writebacks or name in stated:
            continue
        fake = _output_fake(name, fakes)
        stated.add(name)
        layout = boundary_layout(
            name,
            fake,
            allocated=name not in aliased,
            dense=name in dense_names and name not in aliased,
        )
        tag, strides = layout_spec(layout)
        rows.append((name, tag, list(strides)))
    return rows


def _output_alias_rows(program: Any) -> list[tuple[str, str, int]]:
    """One ``(output, owner)`` row per user output whose traced example value
    shares its STORAGE with an earlier boundary tensor: a graph input, a
    writeback, or an earlier output. Eager hands the caller a view of that
    tensor, so the runtime binds the output on the owner's buffer and the
    call returns a view. This is read off the fake tensors torch traced —
    which storage each value lives in — and states it; nothing is derived
    from op names."""
    fakes = _node_fakes(program)
    names: list[str] = []
    for spec in list(program.graph_signature.input_specs) + list(
        program.graph_signature.output_specs
    ):
        if isinstance(spec.arg, ConstantArgument):
            continue
        name = getattr(spec.arg, "name", None)
        if name is not None and name not in names:
            names.append(name)
    owner_by_storage: dict[int, str] = {}
    outputs = {
        getattr(spec.arg, "name", None)
        for spec in program.graph_signature.output_specs
        if spec.kind.name == "USER_OUTPUT"
    }
    # Rows carry the view's element offset RELATIVE to its owner, so the
    # returned view addresses the owner's storage where eager's does. Two
    # outputs that are views of one INTERMEDIATE share a storage too, but
    # neither is the other's base: a view is only bound on an earlier
    # output when it lies inside that output's own element span, and
    # otherwise gets a buffer of its own.
    rows: list[tuple[str, str, int]] = []
    for name in names:
        fake = fakes.get(name)
        if not isinstance(fake, torch.Tensor):
            continue
        storage = fake.untyped_storage()._cdata
        owner = owner_by_storage.setdefault(storage, name)
        if owner == name or name not in outputs:
            continue
        offset = int(fake.storage_offset()) - int(fakes[owner].storage_offset())
        if owner in outputs:
            inside = _element_span(fake)
            holds = _element_span(fakes[owner])
            if inside is None or holds is None or offset < 0 or offset + inside > holds:
                continue
        rows.append((name, owner, offset))
    return rows


def _element_span(fake: torch.Tensor) -> int | None:
    """Elements a tensor reaches from its own first element: the last
    element its strides address, plus one. ``None`` when an extent or
    stride is symbolic, so a caller stays conservative."""
    span = 1
    for size, stride in zip(fake.shape, fake.stride()):
        if isinstance(size, torch.SymInt) or isinstance(stride, torch.SymInt):
            return None
        if size == 0:
            return 0
        span += (int(size) - 1) * int(stride)
    return span


def _refuse_overlapping_writebacks(
    named: Sequence[tuple[str, torch.Tensor]], writebacks: frozenset
) -> None:
    """Two boundary tensors whose device storage overlaps are refused when
    either one is written through.

    Read-only aliasing — tied weights, a tensor passed twice — is two
    External buffers carrying one address, which is a fact about the
    caller's memory and harmless. A writeback is not: the runtime knows
    one buffer per binding, so a write through one of an overlapping pair
    would land in the other's reads with no edge ordering them. Refused by
    name rather than bound.

    This is checked on every call: Dynamo guards tensor identity, not
    storage overlap, so a program compiled on distinct tensors can be
    called as ``fn(x, x[:])``.
    """
    spans = [(name, *storage_span(tensor)) for name, tensor in named]
    for index, (name, start, stop) in enumerate(spans):
        for other, other_start, other_stop in spans[index + 1 :]:
            if start >= other_stop or other_start >= stop:
                continue
            target = next((row for row in (name, other) if row in writebacks), None)
            if target is None:
                continue
            raise UnsupportedBoundary(
                f"{name!r} and {other!r} share device storage and {target!r} is "
                "written back into; one buffer per binding cannot order a write "
                "against the other's reads"
            )


def _allocate_output(
    binding: Binding,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    span: int,
    device: torch.device,
) -> tuple[torch.Tensor, int, int]:
    """One output's storage, plus the address and byte count its buffer is
    bound at.

    The plan discloses the span its backing buffer covers, which exceeds
    the output's own bytes when the plan elected a view of the escape cell
    it writes through. Allocating the span is what keeps that write inside
    storage PyTorch owns; the tensor handed back is a view of it at the
    declared strides, and reaches no further than the span the runtime
    computed from the same layout.
    """
    component_dtype = storage_dtype(binding.dtype)
    dense_storage = torch.empty_strided(
        shape, strides, dtype=component_dtype, device=device
    )
    dense = (
        torch.view_as_complex(dense_storage)
        if complex_component_dtype(binding.dtype) is not None
        else dense_storage
    )
    if span <= dense.untyped_storage().nbytes():
        return dense, dense.data_ptr(), buffer_nbytes(dense)
    base = torch.empty(span, dtype=torch.uint8, device=device)
    # A span that is not a whole number of elements is viewed as the whole
    # elements it holds; the trailing bytes stay the runtime's to write.
    element = torch.empty((), dtype=component_dtype).element_size()
    whole = base[: span - span % element].view(component_dtype)
    storage_view = whole.as_strided(shape, strides)
    tensor = (
        torch.view_as_complex(storage_view)
        if complex_component_dtype(binding.dtype) is not None
        else storage_view
    )
    return tensor, base.data_ptr(), span


class CompiledModel:
    """One compiled graph on the CUDA-lite runtime.

    Executions are zero-copy and the intermediate arena is PyTorch-owned:

    * every boundary tensor is bound by BUFFER ID to the caller's device
      pointer; a writeback and the input it mutates are one buffer and one
      pointer;
    * every argument, held constant and freshly allocated output is
      addressed on each call;
    * the intermediate-scratch arena is ``caching_allocator_alloc``'d for the
      duration of the call and ``caching_allocator_delete``'d right after, so
      PyTorch accounts for it and can reuse the block next call.
    """

    # Whether each call evaluates the runtime checks torch asserted in the
    # graph (a user's ``torch._check`` on a size). Binding does not depend
    # on them: set this to ``False``, on the class or on one model, and
    # calls run unchecked.
    runtime_assertions = True

    def __init__(
        self,
        graph: Any,
        input_bindings: Sequence[Binding],
        output_bindings: Sequence[Binding],
        held_tensors: dict[str, torch.Tensor] | None = None,
        held_bindings: Sequence[Binding] = (),
        output_aliases: dict[str, tuple[str, int]] | None = None,
        device_staging: dict[str, torch.Tensor] | None = None,
        shape_carrier_indices: Sequence[int] = (),
    ):
        self._graph = graph
        # Output name -> (the boundary tensor whose storage it is a view of,
        # the view's element offset relative to that tensor).
        self._output_aliases: dict[str, tuple[str, int]] = dict(output_aliases or {})
        self._output_names = list(graph.output_names)
        self._input_bindings = list(input_bindings)
        self._input_names = [binding.name for binding in self._input_bindings]
        # The program's boundary, as the translation states it. A call
        # passes one value per argument slot: `(kind, name, read, symbol)`.
        # A tensor the program reads is bound by address, and an integer
        # that is a symbol binds it.
        self._slots = list(graph.input_slots)
        self._output_bindings = list(output_bindings)
        # The tensor constants the graph holds, by graph input name. Their
        # declared bindings are kept because a held tensor is checked and
        # re-addressed every call, like an argument.
        self._held: dict[str, torch.Tensor] = dict(held_tensors or {})
        self._held_bindings = list(held_bindings)
        # Rank-zero CPU tensors are legal scalar operands of CUDA operations
        # in eager PyTorch. They keep their authored host identity at the
        # Python boundary while this persistent mirror supplies device bytes
        # to the runtime. Its contents are refreshed on every invocation.
        self._device_staging: dict[str, torch.Tensor] = dict(device_staging or {})
        # Dynamo can prune a tensor whose data is unused while retaining its
        # symbolic extent as a scalar graph argument. Export cannot represent
        # a raw SymInt input, so those positions are compiled as one-byte,
        # stride-zero tensor views whose shape carries the authored value.
        self._shape_carrier_indices = frozenset(shape_carrier_indices)
        # Fixed once a program is searched; the per-execution arena sizes to it.
        self._arena_bytes = graph.arena_bytes()
        self._execution_arena: torch.Tensor | None = None
        self._host_staging = graph.allocate_staging()
        # The runtime always launches captured CUDA graphs, which the legacy
        # default stream cannot host, so it runs on a dedicated side stream
        # ordered against the caller's stream with events.
        self._side_stream: torch.cuda.Stream | None = None
        self._output_mutations = graph.output_mutations
        # The graph inputs this program writes back into. While it is
        # empty, overlapping boundary tensors are read-only aliasing and
        # need no per-call check.
        self._writebacks = frozenset(
            mutation for mutation in self._output_mutations if mutation is not None
        )

    def _boundary_tensor(
        self,
        name: str,
        inputs: Sequence[torch.Tensor],
        out_tensors: Sequence[torch.Tensor | None],
    ) -> torch.Tensor:
        """The live tensor a boundary name stands for on this call: an
        argument, a held constant, a writeback's destination, or an output
        allocated this call."""
        if name in self._input_names:
            return inputs[self._input_names.index(name)]
        if name in self._held:
            return self._held[name]
        if name in self._output_names:
            index = self._output_names.index(name)
            mutation = self._output_mutations[index]
            if mutation is not None:
                return self._mutation_destination(mutation, inputs)
            tensor = out_tensors[index]
            if tensor is not None:
                return tensor
        raise RuntimeError(
            f"luminal_cuda_lite: {name!r} is not a boundary tensor this call holds"
        )

    def _mutation_destination(
        self, mutation: str, inputs: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """The tensor a writeback landed in: the argument whose buffer the
        mutation output shares."""
        if mutation in self._input_names:
            return inputs[self._input_names.index(mutation)]
        raise RuntimeError(
            f"luminal_cuda_lite: mutation target {mutation!r} is not an argument "
            "the program reads"
        )

    def rows(self, *args: Any) -> list:
        """Run one call and return the tensor the program wrote in each
        row: the caller's own tensor for a writeback, a view of its owner
        for an alias, a freshly allocated tensor otherwise."""
        # One value per argument slot, in order. Nothing is filtered: an
        # argument the program does not read is not looked at, and a value
        # of the wrong type for a slot it reads is refused by the slot's
        # name.
        if len(args) != len(self._slots):
            raise RuntimeError(
                f"luminal_cuda_lite expected {len(self._slots)} inputs, got {len(args)}"
            )
        inputs: list[torch.Tensor] = []
        integers: list[tuple[str, str | None, int]] = []
        for (kind, name, read, symbol), value in zip(self._slots, args):
            if kind == "tensor" and read:
                inputs.append(tensor_argument(name, value))
            elif kind == "int" and symbol is not None:
                integers.append((name, symbol, integer_argument(name, value)))
            # Any other argument is not looked at. A tensor no node reads
            # is never touched, and any other symbolic scalar is the
            # expression torch recorded for it: the program reads that,
            # never the call's value.
        # A program whose arguments are all integers still runs on a device:
        # the one its held tensors are on, else the current CUDA device.
        device = (
            inputs[0].device
            if inputs
            else next(
                (tensor.device for tensor in self._held.values()),
                torch.device("cuda", torch.cuda.current_device()),
            )
        )
        for value in inputs:
            if value.device != device:
                raise RuntimeError(
                    "luminal_cuda_lite requires all inputs on one device, got "
                    f"{device} and {value.device}"
                )
        stream = torch.cuda.current_stream(device)
        if torch.cuda.is_current_stream_capturing():
            # The runtime allocates per call and launches its own captured
            # graphs on a side stream, neither of which an outer capture
            # can record.
            raise RuntimeError(
                "luminal_cuda_lite cannot run while the caller's stream is "
                "capturing a CUDA graph"
            )
        if self._side_stream is None:
            self._side_stream = torch.cuda.Stream(device=device)
        side = self._side_stream

        # CHECK EVERYTHING BEFORE ADDRESSING ANYTHING: every tensor this
        # call binds — inputs, held tensors, freshly allocated outputs — is
        # checked here, and the pointers go in afterwards inside the `try`
        # whose `finally` clears them, so no refusal can leave one standing.
        # A tensor whose dtype, rank, extents or element strides are not the
        # declared ones is refused by name. The dimension map is the whole
        # call's, so a stride declared over a dimension ANOTHER input
        # carries is still checked here.
        bound = list(zip(self._input_bindings, inputs)) + [
            (binding, self._held[binding.name]) for binding in self._held_bindings
        ]
        dims = call_dim_values(bound, integers)
        for binding, value in bound:
            check_binding(binding, value, dims)
        if self._writebacks:
            # Dynamo guards tensor identity, not storage overlap, so a
            # program compiled on distinct tensors can still be called with
            # two views of one allocation.
            _refuse_overlapping_writebacks(
                list(zip(self._input_names, inputs)) + list(self._held.items()),
                self._writebacks,
            )

        host_scalars = [
            (binding.name, value) for binding, value in bound if binding.host_staged
        ]
        if capturing and host_scalars:
            raise RuntimeError(
                "external CUDA graph capture cannot preserve a rank-zero CPU scalar "
                "boundary; CUDA-lite refuses instead of changing its authored device"
            )
        # Refresh after all boundary checks, on the caller's stream. The side
        # stream waits for this stream below before any kernel can read the
        # persistent mirrors.
        for name, value in host_scalars:
            staged = self._device_staging.get(name)
            if staged is None or staged.device != device or staged.dtype != value.dtype:
                staged = torch.empty((), dtype=value.dtype, device=device)
                self._device_staging[name] = staged
            staged.copy_(value)

        # The dimensions THIS call states, read off its every input at once:
        # a compound extent is checked against them, so reading input by
        # input would check it against what the call before left behind.
        # Refused here, before any pointer is set.
        self._graph.bind_input_shapes(
            [(binding.name, list(value.shape)) for binding, value in bound],
            [(name, value) for name, _, value in integers],
        )
        if self.runtime_assertions:
            self._graph.check_assertions()

        # Output shapes depend on this call's dims, so they are read after
        # the input shapes are bound rather than cached at compile time.
        output_shapes = self._graph.output_shapes

        # Allocate every output that is not a writeback, AT THE STRIDES IT
        # IS BOUND AT: the declared layout at this call's dimensions, which
        # is what eager gives this output. A writeback's buffer IS its
        # target input's. Allocate under the side stream so the caching
        # allocator records the stream that will write them.
        with torch.cuda.stream(side):
            out_tensors: list[torch.Tensor | None] = []
            # What each output's buffer is addressed with: the base of its
            # storage and the byte span the plan writes through it, which is
            # the tensor's own span only when the plan writes it densely.
            out_spans: list[tuple[int, int] | None] = []
            for index, binding in enumerate(self._output_bindings):
                if self._output_mutations[index] is not None:
                    out_tensors.append(None)
                    out_spans.append(None)
                    continue
                name = binding.name
                if name in self._output_aliases:
                    out_tensors.append(None)
                    out_spans.append(None)
                    continue
                # The translated graph exposes physical boundary shapes. A
                # complex value therefore already has its trailing extent-2
                # real/imaginary storage axis here.
                shape = tuple(output_shapes[index])
                # The plan was retargeted onto the caller's buffer at search;
                # a plan that writes this output somewhere else is a runtime
                # invariant broken, not a call this caller can fix.
                backing = self._graph.output_backing_buffer(name)
                if backing != binding.buffer:
                    raise RuntimeError(
                        f"luminal_cuda_lite: output {name!r} is bound on buffer "
                        f"{binding.buffer}, but the installed plan writes it into "
                        f"buffer {backing}"
                    )
                declared = tuple(declared_strides(binding, shape, dims))
                elected = tuple(self._graph.output_elected_strides(name))
                # Match check_binding's significant-stride contract: an
                # empty tensor addresses nothing, and singleton axes never
                # advance an address. Allocate at eager's declared strides.
                if len(elected) != len(declared) or (
                    0 not in shape
                    and any(
                        size > 1 and got != want
                        for size, got, want in zip(shape, elected, declared)
                    )
                ):
                    raise RuntimeError(
                        f"luminal_cuda_lite: output {name!r} is elected at element "
                        f"strides {elected}, and eager's are {declared}. This backend "
                        "returns outputs in eager's layout and the plan elected a "
                        "different one (LUM-829 covers making this a toggle)."
                    )
                # A view of another boundary tensor has that tensor's storage:
                # nothing to allocate or address, the owner's binding does it.
                if name in self._output_aliases:
                    out_tensors.append(None)
                    out_spans.append(None)
                    continue
                # The span the plan writes through this buffer, at this call's
                # dimensions: the allocation is sized to it, never to the
                # tensor alone.
                span = self._graph.output_span_bytes(name)
                tensor, base_ptr, base_bytes = _allocate_output(
                    binding, shape, declared, span, device
                )
                # The allocation is checked against the binding the runtime
                # writes through — rank, extents, element strides — so a
                # disagreement is refused by name rather than written past.
                check_binding(binding, tensor, dims)
                out_tensors.append(tensor)
                out_spans.append((base_ptr, base_bytes))

        # Order the side stream after everything the caller enqueued: this is
        # what makes reading the caller's inputs safe without a host sync.
        side.wait_stream(stream)

        # Per-execution intermediate arena from PyTorch's caching allocator,
        # associated with the stream that uses it.
        arena_bytes = max(self._arena_bytes, 1)
        arena = torch.cuda.caching_allocator_alloc(arena_bytes, device, side)
        self._graph.use_borrowed_stream(side.cuda_stream)
        # EVERY CHECK IS BEHIND US: the addresses go in here and come out in
        # `finally`, so no refusal of this call can leave one standing.
        per_call: list[int] = []
        try:
            # CUDA inputs bind directly. Rank-zero CPU scalar operands bind
            # their exact-value device mirrors refreshed above.
            for binding, value in zip(self._input_bindings, inputs):
                if binding.host_staged:
                    value = self._device_staging[binding.name]
                self._graph.set_device_ptr(
                    binding.buffer, value.data_ptr(), buffer_nbytes(value)
                )
                per_call.append(binding.buffer)

            # Held tensors are re-addressed rather than cleared: the address a
            # constant has now is the one this execution reads, and leaving it
            # set is what makes a skipped argument binding — never a held one —
            # the thing an execute refuses by name.
            for binding in self._held_bindings:
                tensor = self._held[binding.name]
                if binding.host_staged:
                    tensor = self._device_staging[binding.name]
                self._graph.set_device_ptr(
                    binding.buffer, tensor.data_ptr(), buffer_nbytes(tensor)
                )

            for binding, tensor, spanned in zip(
                self._output_bindings, out_tensors, out_spans
            ):
                if tensor is None:
                    continue
                base_ptr, base_bytes = spanned
                self._graph.set_device_ptr(binding.buffer, base_ptr, base_bytes)
                per_call.append(binding.buffer)

            self._graph.execute(arena, arena_bytes, self._host_staging)
        finally:
            torch.cuda.caching_allocator_delete(arena)
            # These addresses belong to this call only: forget them, so an
            # execute that skipped a binding refuses by name instead of
            # reading storage the caller has released.
            for buffer in per_call:
                self._graph.clear_device_ptr(buffer)

        # Hand ordering back to the caller's stream for the returned tensors.
        stream.wait_stream(side)

        written: list = []
        for index, mutation in enumerate(self._output_mutations):
            if mutation is not None:
                # The write already landed in the caller's tensor.
                written.append(self._mutation_destination(mutation, inputs))
                continue
            tensor = out_tensors[index]
            binding = self._output_bindings[index]
            if binding.name in self._output_aliases:
                # Eager returns a view of a tensor the caller already
                # holds; so does this call, at the strides eager gives it.
                owner_name, offset = self._output_aliases[binding.name]
                owner = self._boundary_tensor(owner_name, inputs, out_tensors)
                shape = tuple(output_shapes[index])
                strides = tuple(declared_strides(binding, shape, dims))
                tensor = owner.as_strided(
                    shape, strides, owner.storage_offset() + offset
                )
            written.append(tensor)
        return written


def _compile_local_graph(
    program: LoweredGraph,
    example_inputs: Sequence[Any],
    search_iterations: int | None = None,
    search_log: bool = False,
    device_budget_bytes: int | None = None,
    max_intermediate_bytes: int | None = None,
    dense_outputs: frozenset = frozenset(),
) -> CompiledModel:
    """Compile one lowered AOTAutograd graph with the CUDA-lite runtime.

    ``example_inputs`` holds one example value per argument slot. They are
    AOTAutograd's fake tensors: the boundary reads dtypes, extents and
    strides from them and addresses nothing until a call.
    ``dense_outputs`` are the output leaves whose layout this backend
    chooses (row-major) rather than eager's. An op the translator does not
    lower fails here, by name.
    """
    leaves = [
        getattr(spec.arg, "name", None)
        for spec in program.graph_signature.output_specs
        if spec.kind.name == "USER_OUTPUT"
    ]
    dense_names = frozenset(
        leaves[i] for i in dense_outputs if i < len(leaves) and leaves[i]
    )

    # Read every boundary tensor's element strides and declare them with
    # the program: the runtime binds what the caller has, or refuses it.
    _refuse_unbound_outputs(program)
    # The program states its boundary before anything else is read: a
    # tensor argument no node reads is not looked at, so it may live
    # anywhere and lie any way.
    program_json = program.program_json()
    arguments, _, _ = _luminal.boundary_plan(program_json)
    unread = frozenset(
        name for kind, name, read, _ in arguments if kind == "tensor" and not read
    )
    rows = _boundary_tensors(program, example_inputs, unread)
    tensors = {name: value for name, _, value, _ in rows}
    layouts = {
        name: boundary_layout(name, value, fake) for name, _, value, fake in rows
    }
    shapes = {name: boundary_shape(value, fake) for name, _, value, fake in rows}
    declared = []
    for name, _, _, _ in rows:
        tag, strides = layout_spec(layouts[name])
        declared.append((name, tag, list(strides)))
    # A user-visible output is declared at the strides EAGER gives it,
    # read from the traced fake value exactly like an input: what the
    # caller receives has the strides the uncompiled program hands back,
    # never a contiguous substitute.
    declared_outputs = _output_layout_rows(program, dense_names)
    # An output that is a view of another boundary tensor is bound on
    # that tensor's buffer; the caller receives a view of what it holds.
    alias_rows = _output_alias_rows(program)
    aliases = {name: (owner, offset) for name, owner, offset in alias_rows}
    graph = _luminal.compile_graph(
        program_json,
        declared,
        declared_outputs,
        [(name, owner) for name, owner, _ in alias_rows],
    )

    # A writeback whose storage overlaps another binding is refused by
    # name. The arguments here are AOTAutograd's fake tensors, which have
    # no storage to compare, so this covers the tensors that are real now
    # (the constants the graph holds); every call checks its own tensors.
    writebacks = frozenset(
        mutation for mutation in graph.output_mutations if mutation is not None
    )
    if writebacks:
        _refuse_overlapping_writebacks(
            [
                (name, value)
                for name, value in tensors.items()
                if not isinstance(value, FakeTensor)
            ],
            writebacks,
        )

    for name in graph.input_names:
        if name not in tensors:
            raise RuntimeError(
                f"the translated program names an input {name!r} the graph signature "
                f"does not declare (declared: {sorted(tensors)})"
            )
    slots = graph.input_slots
    if len(slots) != len(example_inputs):
        raise RuntimeError(
            f"the graph has {len(slots)} arguments "
            f"({', '.join(name for _, name, _, _ in slots)}) and was given "
            f"{len(example_inputs)} example inputs"
        )
    # Seed the symbolic dims from the declared shapes. An integer argument
    # that defines a symbol is profiled at the value torch traced it with.
    graph.bind_input_shapes(
        [
            (
                name,
                [
                    profile_value(size)
                    for size in (
                        (*tensors[name].shape, 2)
                        if complex_component_dtype(tensors[name].dtype) is not None
                        else tensors[name].shape
                    )
                ],
            )
            for name in graph.input_names
        ],
        [
            (name, integer_argument(name, profile_value(value)))
            for (kind, name, _, symbol), value in zip(slots, example_inputs)
            if kind == "int" and symbol is not None
        ],
    )
    # One `Binding` per argument for the per-call check. A constant the
    # graph holds is addressed now as well, so the search can read it.
    held: dict[str, torch.Tensor] = {}
    held_bindings: list[Binding] = []
    input_bindings: list[Binding] = []
    for name, kind, buffer in zip(
        graph.input_names, graph.input_kinds, graph.input_buffers
    ):
        value = tensors[name]
        binding = Binding(
            name,
            buffer,
            value.dtype,
            shapes[name],
            layouts[name],
            host_staged=requires_device_staging(value),
        )
        if kind == "user_input":
            input_bindings.append(binding)
            continue
        addressed = addressed_value(name, value)
        if addressed is None:
            raise UnsupportedBoundary(
                f"{name}: held rank-zero CPU scalar has no concrete value to stage"
            )
        graph.set_device_ptr(buffer, addressed.data_ptr(), buffer_nbytes(addressed))
        held_bindings.append(binding)
        held[name] = value

    # Search runs during this first real call, so its example user tensors are
    # live too. Bind read-only inputs while profiling just like parameters:
    # otherwise the arena planner allocates a second copy even though actual
    # execution reads the caller's storage directly. The Rust runtime keeps
    # declared read/write inputs private, so trying candidates cannot mutate
    # an authored input. Per-call addresses must not survive compilation;
    # CompiledModel installs the current call's pointers later.
    profiled_input_bindings: list[Binding] = []
    for binding in input_bindings:
        value = tensors[binding.name]
        # Region compilation can provide metadata-only FakeTensors. They have
        # no storage to expose, so keep their buffers private during search.
        # This is conservative for memory accounting and the compiled model
        # will still bind the real per-call tensor before execution.
        if isinstance(value, FakeTensor):
            continue
        addressed = addressed_value(binding.name, value)
        if addressed is None:
            continue
        graph.set_device_ptr(
            binding.buffer, addressed.data_ptr(), buffer_nbytes(addressed)
        )
        profiled_input_bindings.append(binding)
    try:
        graph.search(
            search_iterations,
            search_log=search_log,
            device_budget_bytes=device_budget_bytes,
            max_intermediate_bytes=max_intermediate_bytes,
        )
    finally:
        for binding in profiled_input_bindings:
            graph.clear_device_ptr(binding.buffer)

    # WHICH OUTPUTS THE PROGRAM HAS IS THE TRANSLATION'S TO SAY, not the
    # graph signature's: the translator resolves a returned alias of a
    # mutated value onto the writeback itself and may give one value two
    # names, so the outputs and their order are read off the translation
    # and their example values looked up by graph name.
    #
    # The runtime states the layout every output was bound at: a
    # user-visible one at eager's exact strides, a writeback at the layout
    # of the input it mutates. The declared extents are the program's own
    # — an ``int`` per literal axis, the program's symbol per dynamic one —
    # so a call at a new extent is checked against what the program says,
    # not against what the example call happened to have.
    fakes = _node_fakes(program)
    output_bindings = [
        Binding(
            name,
            buffer,
            tensors[mutation].dtype
            if mutation is not None
            else _output_fake(name, fakes).dtype,
            shapes[mutation]
            if mutation is not None
            else boundary_shape(_output_fake(name, fakes)),
            layout_from_spec(name, tag, strides),
        )
        for name, buffer, _dtype_code, mutation, (tag, strides) in zip(
            graph.output_names,
            graph.output_buffers,
            graph.output_dtypes,
            graph.output_mutations,
            graph.output_layouts,
        )
    ]
    return CompiledModel(
        graph, input_bindings, output_bindings, held, held_bindings, aliases
    )
