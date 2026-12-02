"""Runtime for programs compiled by the Luminal CUDA-lite backend.

A compiled graph is a *code object*: plain bytes that hold everything a call
needs and nothing the compiler needed. ``Code`` is that code object as the
object torch holds, calls, saves and loads. ``Compiled`` is what the backend
returns to Dynamo: the callable AOTAutograd builds around a graph's code
objects, in the form torch saves (``SerializableCallable``).

This package is everything a saved program needs at load. It imports no
compiler: not the parser, not the translator, not search, and it compiles no
kernel. Its import path is written into every saved program, so a saved
program loads only where ``luminal_torch_cuda_lite_runtime.Code`` imports.
Nothing promises that another build of this package reads it.
"""

import threading
from typing import Any

from torch._dynamo.aot_compile_types import BundledAOTAutogradSerializableCallable
from torch._inductor.output_code import OutputCode

from . import _runtime

__all__ = ["BoundaryRefusal", "Code", "Compiled"]


class Compiled(BundledAOTAutogradSerializableCallable):
    """What the backend returns for each graph Dynamo hands it: the callable
    AOTAutograd builds around the graph's code objects, as torch's
    ``SerializableCallable``.

    ``Compiled.serialize_compile_artifacts(compiled)`` is its bytes, and
    ``Compiled.deserialize_compile_artifacts(data)`` a ``Compiled`` again,
    in any process where this package imports: no compiler is needed.
    torch's ``aot_compile`` saves it the same way, by this class.
    """

    # torch's ``aot_compile`` wraps a backend's result in its own bundled
    # callable when the result has a ``serialize``; the base class forwards
    # every attribute to the callable it holds, which has one. This already
    # is that callable, and a saved program keeps this class.
    serialize = None

    @classmethod
    def serialize_compile_artifacts(cls, fn: "Compiled") -> bytes:
        """The bytes of ``fn``: AOTAutograd's saved form of the graph.

        A training graph ``torch.compile`` compiled has none: AOTAutograd
        compiles its backward when the backward first runs, and saves a
        graph only with both. ``aot_compile`` compiles the backward with the
        forward, and saves it."""
        if getattr(fn.compiled_fn, "serialize", None) is None:
            raise RuntimeError(
                "this compiled graph has no saved form: a training graph's backward "
                "is compiled when it first runs, and torch.compile does not save it "
                "(aot_compile compiles it with the forward and saves it); and torch "
                "cannot save a graph called with tensor subclasses (DTensor), whose "
                "metadata does not pickle"
            )
        return super().serialize_compile_artifacts(fn)


# Raised for a tensor the backend cannot bind in place: one that does not
# start at its storage's base, or two that share storage while one is
# written back into. A ``RuntimeError``.
BoundaryRefusal = _runtime.BoundaryRefusal


class Code(OutputCode):
    """One compiled graph.

    ``code`` is the code object's bytes, which is all of it: pickling,
    copying and loading carry those bytes and nothing else. A call drops
    straight into the runtime, which reads torch's argument list itself, runs
    the program on the device and builds the outputs.

    A compiled graph is an ordinary Python object. It may be called on any
    thread and freed on any thread: torch calls a backward graph from its
    autograd thread, for one. It holds one executable, built from the bytes
    on the first call, and its calls run one at a time: a call from another
    thread waits for the one in progress.
    Each call runs on the calling thread's current CUDA stream.
    """

    # Whether each call evaluates the size conditions torch asserted in the
    # graph (a user's ``torch._check`` on a size). Binding does not depend on
    # them: set this to ``False``, on the class or on one code object, and
    # calls run unchecked.
    runtime_assertions = True

    def __init__(self, code: bytes) -> None:
        self.code = bytes(code)
        # torch calls a compiled graph with its arguments in one list. It
        # reads this flag off a wrapper that copies the instance's own
        # attributes, so it is set on the instance.
        self._boxed_call = True
        self._executable = None
        self._building = threading.Lock()

    def _built(self):
        """The one executable, built from the bytes by whichever call is
        first."""
        executable = self._executable
        if executable is None:
            with self._building:
                executable = self._executable
                if executable is None:
                    executable = self._executable = _runtime.Executable(self.code)
        return executable

    def __call__(self, inputs: list) -> Any:
        return self._built()(inputs, self.runtime_assertions)

    def __reduce__(self):
        # Always as this class and these bytes: a saved program names the
        # runtime, whatever built it.
        return (Code, (self.code,))

    def prepare_for_serialization(self) -> None:
        """torch calls this on a copy before it saves. The copy already is
        its saved form."""

    def post_compile(self, example_inputs, constants, graph_kwargs) -> None:
        """torch calls this once on a loaded object. There is nothing to
        rebuild: the executable is built on the first call."""

    def set_triton_bundle(self, triton_bundle: Any) -> None:
        """Part of the ``OutputCode`` interface; there is nothing to bundle."""
