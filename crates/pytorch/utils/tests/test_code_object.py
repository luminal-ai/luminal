"""A compiled graph is a code object: plain bytes that the backend's runtime
package builds every executable from. A saved one is those bytes, and it runs
where the compiler cannot be imported. These run against whichever backend
is selected.
"""

import importlib
import pickle
import subprocess
import sys
import textwrap

import torch
from backend_test_utils import keeping_code, selected_backend

COMPILER = f"luminal_torch_{selected_backend()}_compiler"
RUNTIME = f"luminal_torch_{selected_backend()}_runtime"
# The frontend every compiler shares. A saved program needs neither.
FRONTEND = "luminal_torch_common"

_TOLERANCE = {"atol": 1e-5, "rtol": 1e-5}


def _runtime():
    return importlib.import_module(RUNTIME)


def _compiled(fn, *args, **options):
    compiler = keeping_code(importlib.import_module(COMPILER).Compiler)()
    compiled = torch.compile(fn, backend=compiler, fullgraph=True, **options)
    with torch.no_grad():
        compiled(*args)
    return compiled, compiler


def _affine_inputs(device):
    torch.manual_seed(0)
    return (
        torch.randn(4, 16, device=device),
        torch.randn(16, 8, device=device),
        torch.randn(8, device=device),
    )


def test_a_compiled_graph_is_its_bytes(device):
    """Pickling a compiled graph carries its bytes and names the runtime
    package alone, so loading one imports no compiler. The copy runs."""

    def affine(x, w, b):
        return torch.relu(x @ w + b)

    args = _affine_inputs(device)
    _, compiler = _compiled(affine, *args)
    (code,) = compiler.code_objects

    payload = pickle.dumps(code)
    assert RUNTIME.encode() in payload
    assert COMPILER.encode() not in payload, "a saved program names the runtime alone"
    loaded = pickle.loads(payload)
    assert type(loaded) is _runtime().Code
    assert loaded.code == code.code
    (out,) = loaded(list(args))
    torch.testing.assert_close(out, affine(*args), **_TOLERANCE)


def test_a_saved_program_runs_in_a_process_that_cannot_import_the_compiler(
    device, tmp_path
):
    """A code object is all a saved program needs. A fresh process that
    refuses to import the compiler and the shared frontend, and so has none
    of their entry points, loads it and runs it, with nothing of ours loaded
    but the runtime package."""

    def affine(x, w, b):
        return torch.relu(x @ w + b)

    args = _affine_inputs(device)
    _, compiler = _compiled(affine, *args)
    (code,) = compiler.code_objects

    saved = tmp_path / "program.pkl"
    saved.write_bytes(pickle.dumps(code))
    torch.save(
        {"args": [arg.cpu() for arg in args], "expected": affine(*args).cpu()},
        tmp_path / "call.pt",
    )
    script = textwrap.dedent(
        """
        import importlib.abc, importlib.metadata as metadata, pickle, sys

        program_path, call_path, device, runtime, *blocked = sys.argv[1:]

        class Refuse(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in blocked:
                    raise ImportError(f"{name} is not installed in this process")

        sys.meta_path.insert(0, Refuse())

        # A package that is not installed has no entry points either, such
        # as the one `import torch` calls to register Luminal's log names.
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

        torch.set_float32_matmul_precision("highest")
        with open(program_path, "rb") as file:
            program = pickle.load(file)
        call = torch.load(call_path)
        args = [arg.to(device) for arg in call["args"]]
        for _ in range(3):
            (out,) = program(list(args))
            torch.testing.assert_close(out.cpu(), call["expected"], atol=1e-5, rtol=1e-5)
        loaded = sorted(name for name in sys.modules if name.startswith("luminal"))
        assert all(name.startswith(runtime) for name in loaded), loaded
        print("ran", type(program).__module__)
        """
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(saved),
            str(tmp_path / "call.pt"),
            str(device),
            RUNTIME,
            COMPILER,
            FRONTEND,
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert f"ran {RUNTIME}" in result.stdout, result.stdout
