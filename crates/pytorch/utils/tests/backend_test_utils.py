"""Explicit runtime selection for translator and shared model parity tests."""

import contextlib
import importlib
import logging
import os

import pytest
import torch

# cuBLAS reads this when it creates its handle, before any test runs, and
# deterministic algorithms on CUDA require it. It configures the process,
# once; no test sets it.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def selected_backend():
    name = os.environ.get("LUMINAL_TEST_BACKEND", "reference")
    if name not in {"reference", "cuda_lite"}:
        raise ValueError(f"Unknown test backend: {name}")
    return name


def _backend(inputs):
    name = selected_backend()
    expected = "cuda" if name == "cuda_lite" else "cpu"
    for value in inputs:
        if isinstance(value, torch.Tensor) and value.device.type != expected:
            raise ValueError(
                f"{name} test received a {value.device.type} input; expected {expected}"
            )
    return importlib.import_module(f"luminal_torch_{name}_compiler")


def luminal_backend(gm, example_inputs, options=None):
    return _backend(example_inputs).Compiler(**(options or {}))(gm, example_inputs)


def eager_or_skip_unsupported(model, *inputs):
    """Establish the authored eager reference before compiling parity tests.

    A selected device may not implement every dtype/op combination. Such a
    program has no eager result for the backend to compare against; only
    PyTorch's explicit capability errors are skips, while every other runtime
    error remains a test failure.
    """
    try:
        return model(*inputs)
    except (NotImplementedError, RuntimeError) as error:
        message = str(error).lower()
        capability_errors = (
            "not implemented",
            "not supported",
            "does not have a deterministic implementation",
        )
        if not any(marker in message for marker in capability_errors):
            raise
        pytest.skip(
            f"eager PyTorch does not implement this operation on the selected device: {error}"
        )


class CompileCounter:
    """A ``torch.compile`` backend that counts the graphs Dynamo compiles and
    hands each one on to ``backend``.

    ``count`` is the number of Dynamo graphs: one per traced frame, per
    recompile and per graph break. A training graph counts once, however
    many AOT graphs (forward, backward) the backend makes of it. A test asks
    whether a new size recompiled by reading ``count``.
    """

    def __init__(self, backend):
        self.backend = backend
        self.count = 0

    def __call__(self, gm, example_inputs):
        self.count += 1
        return self.backend(gm, example_inputs)


def compiled_graphs(caplog) -> list[dict]:
    """The facts of every AOT graph a Luminal compiler compiles from here on
    to the end of the test, one dict per graph in the order they compiled.

    Each dict is the ``luminal_graph`` a compiled graph's log line carries
    (``luminal_torch_common.logs.compiled_graph``): its ``backend``, its
    ``phase``, its ``ops`` and its ``dimensions``. The list fills as graphs
    compile, so a test reads it after the calls that compile.

    The line is logged at INFO on a ``luminal_torch_common`` logger, which
    is switched to INFO for the rest of the test, and captured by
    ``caplog``'s handler.
    """
    graphs: list[dict] = []

    def collect(record: logging.LogRecord) -> bool:
        graph = getattr(record, "luminal_graph", None)
        if graph is not None:
            graphs.append(graph)
        return True

    caplog.set_level(logging.INFO, logger="luminal_torch_common")
    caplog.handler.addFilter(collect)
    return graphs


def keeping_code(compiler_class=None):
    """A test-only subclass of a backend's ``Compiler`` that keeps every code
    object it compiles on ``code_objects``, one per AOT graph, in the order
    they compiled. ``compiler_class`` defaults to the selected backend's.

    A compiler keeps no reference to the code objects it returns: torch owns
    them. A test that calls, pickles or frees a code object itself compiles
    through this subclass to get hold of one.

    AOTAutograd calls ``_compile`` once per AOT graph. The reference
    ``Compiler`` is that AOT backend itself. The CUDA ``Compiler`` builds a
    ``CudaAOTBackend`` and hands it every graph, so there the backend it
    builds is replaced with one of this kind.
    """
    if compiler_class is None:
        compiler_class = importlib.import_module(
            f"luminal_torch_{selected_backend()}_compiler"
        ).Compiler

    if hasattr(compiler_class, "_compile"):

        class KeepingCode(compiler_class):
            def __init__(self, *args, **kwargs):
                self.code_objects = []
                super().__init__(*args, **kwargs)

            def _compile(self, gm, example_inputs, *, phase):
                code = super()._compile(gm, example_inputs, phase=phase)
                self.code_objects.append(code)
                return code

        return KeepingCode

    class KeepingCodeCompiler(compiler_class):
        def __post_init__(self):
            super().__post_init__()
            # AOTAutograd holds the backend's ``_compile`` from the moment
            # the backend is built, so the backend is rebuilt, with the same
            # options, as one that keeps its code objects.
            backend = self._backend
            keeping = keeping_code(type(backend))(**backend.compile_options)
            object.__setattr__(self, "_backend", keeping)

        @property
        def code_objects(self):
            return self._backend.code_objects

    return KeepingCodeCompiler


def record_lowered_graphs(monkeypatch) -> list:
    """Record every graph the backend hands to the translator from here on,
    one ``LoweredGraph`` per compiled graph.

    The backend lowers each AOTAutograd graph once, in process, and hands
    the result to the translator. This observes that hand-off.
    """
    from luminal_torch_common import aot_graph

    lowered: list = []
    lower = aot_graph.lower_local_graph

    def recording_lower(gm, example_inputs):
        result = lower(gm, example_inputs)
        lowered.append(result[0])
        return result

    monkeypatch.setattr(aot_graph, "lower_local_graph", recording_lower)
    return lowered


class _Targets:
    """The ATen targets of each recorded graph, read when asked for."""

    def __init__(self, lowered):
        self._lowered = lowered

    def _sets(self):
        return [
            {
                str(node.target)
                for node in program.graph_module.graph.nodes
                if node.op == "call_function"
            }
            for program in self._lowered
        ]

    def __len__(self):
        return len(self._lowered)

    def __getitem__(self, index):
        return self._sets()[index]

    def __iter__(self):
        return iter(self._sets())

    def __eq__(self, other):
        return self._sets() == other

    def __repr__(self):
        return repr(self._sets())


def record_translated_targets(monkeypatch):
    """Record the ATen targets of every graph the backend hands to the
    translator from here on, one set per compiled graph.

    A test uses this to require that an op reached the translator itself
    rather than a decomposition of it, and that a call compiled exactly
    once.
    """
    return _Targets(record_lowered_graphs(monkeypatch))


def _fully_decomposed_backend(**options):
    """The selected backend's AOT compiler with every core decomposition
    applied, instead of the table that leaves the composites the translator
    lowers itself. The translator then sees only primitive ops."""
    name = selected_backend()
    aot = importlib.import_module(f"luminal_torch_{name}_compiler.aot")
    base = aot.ReferenceAOTBackend if name == "reference" else aot.CudaAOTBackend

    def every_core_decomposition():
        return torch.export.default_decompositions().materialize()

    class FullyDecomposed(base):
        decompositions = staticmethod(every_core_decomposition)

    return FullyDecomposed(**options)


def _shapes_spec(model, inputs, dynamic_shapes):
    """``torch.compile``'s shape spec for dynamic dimensions written the way
    ``torch.export`` takes them: one ``{axis: Dim}`` mapping per positional
    input, or ``None`` for a static input."""
    import inspect

    from torch.fx.experimental.dynamic_spec import ShapesSpec, ShapeVar, TensorSpec

    forward = model.forward if isinstance(model, torch.nn.Module) else model
    names = list(inspect.signature(forward).parameters)
    variables: dict[str, ShapeVar] = {}
    params = {}
    for name, value, axes in zip(names, inputs, dynamic_shapes):
        if not axes:
            continue
        sizes = []
        for axis, size in enumerate(value.shape):
            dim = axes.get(axis)
            if dim is None:
                sizes.append(size)
                continue
            # One Dim shared by two inputs is one dimension.
            sizes.append(
                variables.setdefault(
                    dim.__name__,
                    ShapeVar(
                        dim.__name__, min=dim.min, max=dim.max, optimization_hint=size
                    ),
                )
            )
        params[name] = TensorSpec(sizes)
    return ShapesSpec(params=params)


def compile_for_test(model, examples, *, dynamic_shapes=None, **options):
    """Compile ``model`` through the selected backend with every core
    decomposition applied, and return a callable that gives its outputs as
    one flat tuple.

    This is the translator harness for lowerings of primitive ops: the
    graph the translator sees has no composites left. Tests of the
    backend's own path, where composites reach the translator whole, use
    ``torch.compile(..., backend=luminal_backend)``.

    ``dynamic_shapes`` is written the way ``torch.export`` takes it: one
    ``{axis: Dim}`` mapping per positional input. Without one, every shape
    is static.

    The compiled graph is the model's inference graph, as ``torch.export``
    gives it: calls run without autograd, so no backward is compiled for a
    model's parameters. AOTAutograd compiles a backward eagerly once a
    symbolic size is saved for it, and the lowering under test is the
    forward's.
    """
    inputs = tuple(examples) if isinstance(examples, (tuple, list)) else (examples,)
    backend = _fully_decomposed_backend(**options)
    # A test may compile one module several times. Each compilation is its
    # own callable with its own recompile budget.
    if dynamic_shapes:
        compiled = torch.compile(
            model,
            backend=backend,
            fullgraph=True,
            isolate_recompiles=True,
            dynamic_shapes=_shapes_spec(model, inputs, dynamic_shapes),
        )
    else:
        compiled = torch.compile(
            model,
            backend=backend,
            fullgraph=True,
            isolate_recompiles=True,
            dynamic=False,
        )

    def run(*args):
        with torch.no_grad():
            leaves = torch.utils._pytree.tree_leaves(compiled(*args))
        return tuple(leaf for leaf in leaves if leaf is not None)

    return run


@pytest.fixture
def device():
    name = "cuda" if selected_backend() == "cuda_lite" else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        pytest.fail("CUDA parity tests were requested but CUDA is unavailable")
    return torch.device(name)


@pytest.fixture(autouse=True)
def execution_device(device):
    # pytest_configure installs this default before collection, including for
    # module-level constants. Avoid a nested DeviceContext here: PyTorch cannot
    # temporarily disable nested default-device modes while capturing `.item()`.
    assert torch.get_default_device().type == device.type
    yield


def _settings():
    """torch's process-wide settings a test could change: the global state
    Dynamo guards a compiled program on (as a guard that checks it), and the
    precision eager computes at and the compile configs (as a dict)."""
    state = torch._C._dynamo.guards.GlobalStateGuard()
    settings = {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn.deterministic": torch.backends.cudnn.deterministic,
        "cudnn.benchmark": torch.backends.cudnn.benchmark,
    }
    for config in (torch._dynamo.config, torch._functorch.config):
        for key, value in config.get_config_copy().items():
            settings[f"{config.__name__}.{key}"] = value
    return state, settings


@pytest.fixture(autouse=True)
def torch_settings_restored():
    """Each test leaves torch's settings as it found them.

    A test changes a setting by patching it, never by assigning it: an
    assigned setting outlives the test and changes what later tests
    compile, and which tests depends on their order (LUM-1855). A torch
    config (``torch._dynamo.config``, ``torch._functorch.config``) is
    patched with its own ``patch``, which restores aliases such as
    ``cache_size_limit``; ``monkeypatch`` cannot restore one, since from
    pytest 9.2 it undoes a setting kept outside ``__dict__`` by deleting
    it. Checked after every other fixture of the test has torn down, so a
    patch has been undone."""
    state, before = _settings()
    yield
    _, after = _settings()
    changed = [key for key in before if before[key] != after.get(key)]
    if not state.check():
        changed.append(f"global state ({state.reason().strip()})")
    assert not changed, (
        "the test left torch's settings changed; patch a setting instead of "
        f"assigning it: {', '.join(changed)}"
    )


@contextlib.contextmanager
def eager_at_full_precision(cuda: bool, deterministic_algorithms: bool = False):
    """Eager computes at full float32 and, on CUDA, with deterministic cuDNN
    kernels, for the length of the block; the settings are restored after.

    A comparison is only meaningful when both sides compute the same
    function. Eager defaults to TF32 matmuls on Ampere and later, which
    keeps ten mantissa bits and lands about three parts in a thousand from
    the true value, while the CUDA backend asks cuBLASLt for strict float32.
    Pinning eager to the highest precision makes the reference the accurate
    side, so a tolerance failure means a real divergence.

    ``deterministic_algorithms`` also turns on
    ``torch.use_deterministic_algorithms`` on CUDA, as the CUDA backend's
    own tests do. The shared parity suite leaves it off: eager has no
    deterministic CUDA kernel for some operations it compares (``put_``,
    ``scatter_reduce``, ``index_reduce``, ``median``), and with it on eager
    raises instead of computing the reference."""
    matmul = torch.backends.cuda.matmul
    saved = (
        torch.get_float32_matmul_precision(),
        matmul.allow_tf32,
        getattr(matmul, "fp32_precision", None),
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.set_float32_matmul_precision("highest")
    cudnn = contextlib.nullcontext()
    if cuda:
        matmul.allow_tf32 = False
        # torch 2.9 added the per-backend spelling; set it where it exists so
        # the precision is stated in both vocabularies.
        if hasattr(matmul, "fp32_precision"):
            matmul.fp32_precision = "ieee"
        flags = {
            "enabled": True,
            "allow_tf32": False,
            "deterministic": True,
            "benchmark": False,
        }
        if hasattr(torch.backends.cudnn, "fp32_precision"):
            flags["fp32_precision"] = "ieee"
        # Some tests freeze torch's global backend flags; cuDNN's scoped
        # API is the supported way to set its policy after that point.
        cudnn = torch.backends.cudnn.flags(**flags)
        if deterministic_algorithms:
            torch.use_deterministic_algorithms(True)
    try:
        with cudnn:
            yield
    finally:
        precision, matmul_tf32, fp32, algorithms, warn_only = saved
        torch.use_deterministic_algorithms(algorithms, warn_only=warn_only)
        if fp32 is not None:
            matmul.fp32_precision = fp32
        matmul.allow_tf32 = matmul_tf32
        torch.set_float32_matmul_precision(precision)


@contextlib.contextmanager
def resetting_dynamo():
    """Dynamo's caches are cleared when the block is left, however it is
    left: compiled frames do not carry into the next test."""
    try:
        yield
    finally:
        torch._dynamo.reset()


@pytest.fixture(autouse=True)
def reset_dynamo(torch_settings_restored):
    """Each shared test runs under the suite's settings, patched for the
    test: one compile per frame, compile errors raised, and eager at full
    precision. Dynamo's caches are cleared after it."""
    with (
        torch._dynamo.config.patch(recompile_limit=1, suppress_errors=False),
        eager_at_full_precision(cuda=selected_backend() == "cuda_lite"),
    ):
        yield
    torch._dynamo.reset()
