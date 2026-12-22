"""A backend returns each graph Dynamo hands it as torch's
``SerializableCallable``: the runtime's ``Compiled``. Its bytes are the whole
program, and they load and run where the compiler cannot be imported, by the
runtime's class (``Compiled.deserialize_compile_artifacts``) or through
torch's ``aot_compile`` files. These run against whichever backend is
selected.

A graph is also compiled the way a host that traces programs itself does
(vLLM, for one): the backend is called directly, outside Dynamo, on a graph
Dynamo traced and on the fake tensors its placeholders carry.
"""

import importlib
import subprocess
import sys
import textwrap

import pytest
import torch
from backend_test_utils import luminal_backend, selected_backend
from torch._dynamo.aot_compile_types import SerializableCallable
from torch.fx.experimental.dynamic_spec import STATIC, ShapesSpec, ShapeVar, TensorSpec

COMPILER = f"luminal_torch_{selected_backend()}_compiler"
RUNTIME = f"luminal_torch_{selected_backend()}_runtime"
FRONTEND = "luminal_torch_common"

_TOLERANCE = {"atol": 1e-4, "rtol": 1e-4}
_ROWS = (4, 24, 64)


def _block(x, w1, b1, w2, b2):
    hidden = torch.relu(torch.nn.functional.linear(x, w1, b1))
    return torch.nn.functional.linear(hidden, w2, b2) + x


def _weights(device):
    gen = torch.Generator().manual_seed(0)
    return [
        (torch.randn(shape, generator=gen, device="cpu") / 4).to(device)
        for shape in ((32, 16), (32,), (16, 32), (16,))
    ]


def _x(rows, device):
    return torch.randn(
        rows, 16, generator=torch.Generator().manual_seed(rows), device="cpu"
    ).to(device)


def _rows_spec():
    rows = ShapeVar("rows", min=4, max=64, optimization_hint=24)
    return ShapesSpec({"x": TensorSpec([rows, STATIC])})


def _traced(device):
    """A graph Dynamo traced, and the fakes its placeholders carry: what a
    host that traces programs itself hands a compiler."""
    traced = {}

    def keep(gm, example_inputs):
        traced["gm"] = gm
        traced["fakes"] = [
            node.meta["example_value"]
            for node in gm.graph.nodes
            if node.op == "placeholder"
        ]
        return gm.forward

    fn = torch.compile(
        _block, backend=keep, dynamic_shapes=_rows_spec(), fullgraph=True
    )
    with torch.no_grad():
        fn(_x(24, device), *_weights(device))
    return traced["gm"], traced["fakes"]


def _arguments(fakes, rows, device):
    """The real arguments of the traced graph at ``rows``: the size for its
    symbolic integer placeholder, then the tensors in the order traced."""
    tensors = iter([_x(rows, device), *_weights(device)])
    return [rows if isinstance(f, torch.SymInt) else next(tensors) for f in fakes]


def _run_without_compiler(tmp_path, data, calls, load):
    """Load ``data`` in a process where the compiler and the shared frontend
    cannot be imported, and check each call in ``calls`` against its
    expected output. ``load`` is ``compiled`` (the runtime's class) or
    ``aot`` (``torch.compiler.load_compiled_function``)."""
    program = tmp_path / "program.bin"
    program.write_bytes(data)
    torch.save(calls, tmp_path / "calls.pt")
    script = textwrap.dedent(
        """
        import importlib, importlib.abc, importlib.metadata as metadata, json, sys

        program_path, calls_path, device, runtime, load, state, *blocked = sys.argv[1:]

        class Refuse(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in blocked:
                    raise ImportError(f"{name} is not installed in this process")

        sys.meta_path.insert(0, Refuse())
        installed_entry_points = metadata.entry_points

        def entry_points(**params):
            found = installed_entry_points(**params)
            # Without a selection, Python 3.10 and 3.11 return the entry
            # points grouped by name, as a dict, not one collection.
            if isinstance(found, dict):
                found = [entry for group in found.values() for entry in group]
            return metadata.EntryPoints(
                entry for entry in found if entry.module.split(".")[0] not in blocked
            )

        metadata.entry_points = entry_points

        import torch

        # An aot_compile'd function guards on torch's global state, as
        # torch's GlobalStateGuard reads it. This process takes the
        # compiling one's: what it can set is set, and torch's guard then
        # checks all of it, naming what this process could not reproduce.
        compiled_under = json.loads(state)
        torch.use_deterministic_algorithms(
            compiled_under["deterministic_algorithms"],
            warn_only=compiled_under["deterministic_algorithms_warn_only"],
        )
        torch.set_num_threads(compiled_under["num_threads"])
        # cuBLAS's TF32 switch, which an environment can turn on by default
        # (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE).
        torch.backends.cuda.matmul.allow_tf32 = compiled_under["allow_tf32"]
        guard = torch._C._dynamo.guards.GlobalStateGuard()
        guard.__setstate__(state)
        with open(program_path, "rb") as file:
            if load == "compiled":
                compiled = importlib.import_module(runtime).Compiled
                program = compiled.deserialize_compile_artifacts(file.read())
                assert type(program) is compiled, type(program)
            else:
                program = torch.compiler.load_compiled_function(
                    file, f_globals={"torch": torch}
                )
        # The tests compile inside the fixture's ``torch.device`` mode, and an
        # aot_compile'd function guards on the function modes it compiled
        # under: it is called under the same one.
        with torch.no_grad(), torch.device(device):
            assert guard.check(), (
                "this process does not run under the compiling one's global "
                f"state: {guard.reason()}"
            )
            for args, expected in torch.load(calls_path):
                args = [a.to(device) if torch.is_tensor(a) else a for a in args]
                out = program(*args)
                out = out[0] if isinstance(out, (tuple, list)) else out
                torch.testing.assert_close(out.cpu(), expected, atol=1e-4, rtol=1e-4)
        loaded = sorted(name for name in sys.modules if name.startswith("luminal"))
        assert all(name.startswith(runtime) for name in loaded), loaded
        print("ran", len(torch.load(calls_path)), "calls")
        """
    )
    device = "cuda" if selected_backend() == "cuda_lite" else "cpu"
    # The state the programs compiled under: the tests compile without
    # gradients.
    with torch.no_grad():
        state = torch._C._dynamo.guards.GlobalStateGuard().__getstate__()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(program),
            str(tmp_path / "calls.pt"),
            device,
            RUNTIME,
            load,
            state,
            COMPILER,
            FRONTEND,
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert f"ran {len(calls)} calls" in result.stdout, result.stdout


def test_torch_compile_returns_a_serializable_callable(device):
    """What a backend returns to Dynamo is a ``SerializableCallable`` of the
    runtime's class, and calls through ``torch.compile`` run it."""
    returned = []

    def backend(gm, example_inputs):
        returned.append(luminal_backend(gm, example_inputs))
        return returned[-1]

    fn = torch.compile(
        _block, backend=backend, dynamic_shapes=_rows_spec(), fullgraph=True
    )
    with torch.no_grad():
        for rows in _ROWS:
            args = (_x(rows, device), *_weights(device))
            torch.testing.assert_close(fn(*args), _block(*args), **_TOLERANCE)
    (compiled,) = returned
    assert isinstance(compiled, SerializableCallable)
    assert type(compiled) is importlib.import_module(RUNTIME).Compiled


def test_a_graph_traced_elsewhere_compiles_from_its_fakes(device):
    """A host that traces programs itself calls the backend directly, outside
    Dynamo, on the traced graph and the fakes its placeholders carry. The
    dimension keeps the range the trace gave it."""
    gm, fakes = _traced(device)
    compiled = importlib.import_module(COMPILER).Compiler()(gm, fakes)
    with torch.no_grad():
        for rows in _ROWS:
            out = compiled(*_arguments(fakes, rows, device))
            out = out[0] if isinstance(out, (tuple, list)) else out
            expected = _block(_x(rows, device), *_weights(device))
            torch.testing.assert_close(out, expected, **_TOLERANCE)


def test_its_bytes_run_where_the_compiler_cannot_be_imported(device, tmp_path):
    gm, fakes = _traced(device)
    compiled = importlib.import_module(COMPILER).Compiler()(gm, fakes)
    data = type(compiled).serialize_compile_artifacts(compiled)
    calls = [
        (
            [
                a.cpu() if torch.is_tensor(a) else a
                for a in _arguments(fakes, rows, device)
            ],
            _block(_x(rows, device), *_weights(device)).cpu(),
        )
        for rows in _ROWS
    ]
    _run_without_compiler(tmp_path, data, calls, "compiled")


def test_an_aot_compiled_file_runs_where_the_compiler_cannot_be_imported(
    device, tmp_path
):
    """``aot_compile`` saves the backend's result by its own class, so the
    saved file needs the runtime and nothing else."""
    compiled = torch.compile(_block, backend=luminal_backend, fullgraph=True)
    example = _x(24, device)
    torch._dynamo.mark_dynamic(example, 0, min=4, max=64)
    with torch.no_grad():
        aot = compiled.aot_compile(((example, *_weights(device)), {}))
    path = tmp_path / "aot.pt"
    aot.save_compiled_function(str(path))
    calls = [
        (
            [_x(rows, "cpu"), *(w.cpu() for w in _weights(device))],
            _block(_x(rows, device), *_weights(device)).cpu(),
        )
        for rows in _ROWS
    ]
    _run_without_compiler(tmp_path, path.read_bytes(), calls, "aot")


def test_a_training_graph_from_torch_compile_refuses_to_save(device):
    """``torch.compile`` compiles a training graph's backward when it first
    runs, and AOTAutograd saves a graph only with both, so saving one is
    refused by name. ``aot_compile`` compiles the backward with the forward
    and saves it (``test_aot_compile``'s training round trip)."""
    returned = []

    def backend(gm, example_inputs):
        returned.append(luminal_backend(gm, example_inputs))
        return returned[-1]

    w = torch.randn(16, 8, device=device, requires_grad=True)
    fn = torch.compile(
        lambda x: torch.relu(x @ w).sum(), backend=backend, fullgraph=True
    )
    fn(torch.randn(4, 16, device=device)).backward()
    assert w.grad is not None
    (compiled,) = returned
    with pytest.raises(RuntimeError, match="no saved form"):
        type(compiled).serialize_compile_artifacts(compiled)


@torch._dynamo.allow_in_graph
def _doubled(t):
    return t * 2


@torch._dynamo.allow_in_graph
def _tripled(t):
    return t * 3


def test_graphs_torch_cannot_key_each_compile_to_their_own_program(device):
    """A graph AOTAutograd cannot compute a cache key for is keyed by a
    random draw. Here each graph calls a Python function Dynamo keeps in the
    graph (``allow_in_graph``), which the key refuses to hash. Dynamo
    restores Python's random state around each frame it compiles, so without
    care the second such graph draws the first one's key and is handed its
    program from the cache: `second` would return `first`'s values
    (LUM-1855)."""

    def first(t):
        return _doubled(t) + 1

    def second(t):
        return _tripled(t) + 1

    t = torch.randn(4, 3, generator=torch.Generator().manual_seed(0), device="cpu").to(
        device
    )
    for fn in (first, second):
        compiled = torch.compile(fn, backend=luminal_backend, fullgraph=True)
        with torch.no_grad():
            torch.testing.assert_close(compiled(t), fn(t), **_TOLERANCE)


def _nonce_keys(compile_):
    """The reasons AOTAutograd gave for keying a graph by a random draw
    while ``compile_`` ran."""
    import logging

    reasons = []

    class Fallbacks(logging.Handler):
        def emit(self, record):
            if "falling back to nonce" in record.getMessage():
                reasons.append(str(record.exc_info[1]) if record.exc_info else "")

    logger = logging.getLogger("torch._functorch._aot_autograd.autograd_cache")
    handler, level = Fallbacks(level=logging.INFO), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        compile_()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return reasons


def test_a_graph_compiled_outside_dynamo_is_keyed(device):
    """A host that compiles a graph it traced calls the backend outside a
    Dynamo compile; the graph is keyed as it would be inside one, from the
    shape environment its own placeholders carry."""
    gm, fakes = _traced(device)
    compiler = importlib.import_module(COMPILER).Compiler()
    assert _nonce_keys(lambda: compiler(gm, fakes)) == []


def test_a_tensor_built_from_a_symbolic_value_is_keyed(device):
    """Dynamo writes ``torch.tensor`` of a symbolic value as
    ``torch._refs.tensor``, which AOTAutograd's key does not list; it is
    marked cacheable for the compile, so the graph is keyed."""
    from torch.fx.experimental.dynamic_spec import IntVar

    def program(t, n):
        return torch.where(torch.tensor(n > 3, device=t.device), t, -t)

    t = torch.randn(4, 3, generator=torch.Generator().manual_seed(0), device="cpu").to(
        device
    )
    compiled = torch.compile(
        program,
        backend=luminal_backend,
        fullgraph=True,
        dynamic_shapes=ShapesSpec(params={"n": IntVar("n", min=0, max=16)}),
    )

    def run():
        with torch.no_grad():
            for n in (5, 6):
                torch.testing.assert_close(compiled(t, n), program(t, n), **_TOLERANCE)

    assert _nonce_keys(run) == []
