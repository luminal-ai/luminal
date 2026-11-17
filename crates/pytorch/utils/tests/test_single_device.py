"""The single-device rule is an opt-in validation, not part of translation.

A program whose tensors live on more than one device is refused only by
``validate_single_device``, which a backend calls when it wants the rule.
Boundary planning reads such a program without refusing it. The reference
and CUDA-lite compilers opt in, so their compile entry refuses it.
"""

import importlib
import json

import pytest
import torch
from backend_test_utils import luminal_backend, record_lowered_graphs, selected_backend


def _native():
    return importlib.import_module(
        f"luminal_torch_{selected_backend()}_compiler._luminal"
    )


def _lowered_program(device, monkeypatch) -> bytes:
    lowered = record_lowered_graphs(monkeypatch)

    def model(x):
        return x * 2 + 1

    x = torch.ones(4, device=device)
    compiled = torch.compile(model, backend=luminal_backend, fullgraph=True)
    torch.testing.assert_close(compiled(x), model(x))
    (program,) = lowered
    return program.program_json()


def _moved_to_another_device(program: bytes) -> bytes:
    """The same program with its computed values stated on another device:
    what a value moved with ``.to(...)`` inside the graph looks like."""
    payload = json.loads(program)
    graph = payload["graph_module"]["graph"]
    inputs = {
        entry["as_tensor"]["name"]
        for entry in graph["inputs"]
        if isinstance(entry, dict) and "as_tensor" in entry
    }
    moved = False
    for name, meta in graph["tensor_values"].items():
        if name not in inputs:
            meta["device"] = {"type": "meta"}
            moved = True
    assert moved, "the program computes no tensor"
    return json.dumps(payload).encode()


def test_the_single_device_rule_is_an_opt_in_validation(device, monkeypatch):
    native = _native()
    program = _lowered_program(device, monkeypatch)
    native.validate_single_device(program)

    moved = _moved_to_another_device(program)
    # Planning the boundary does not decide the rule.
    native.boundary_plan(moved)
    # The validation does, naming the moved value and both devices.
    with pytest.raises(RuntimeError, match="moving tensors between devices"):
        native.validate_single_device(moved)


def test_this_backend_opts_into_the_single_device_rule(device, monkeypatch):
    native = _native()
    moved = _moved_to_another_device(_lowered_program(device, monkeypatch))
    # The CUDA entry also takes the boundary layouts, which the refusal
    # comes before.
    layouts = ([], [], []) if selected_backend() == "cuda_lite" else ()
    with pytest.raises(RuntimeError, match="moving tensors between devices"):
        native.compile_graph(moved, *layouts)
