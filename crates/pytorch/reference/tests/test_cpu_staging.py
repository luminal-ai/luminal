"""Reference-owned host-byte staging and empty-buffer tests."""

import pytest
import torch
from luminal_torch_reference_compiler import Compiler
from test_dtype_boundary import BoundaryNoopModel, EmptyWeightModel

luminal_backend = Compiler()


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.bool, id="bool"),
        pytest.param(torch.uint8, id="uint8"),
        pytest.param(torch.int8, id="int8"),
        pytest.param(torch.int16, id="int16"),
        pytest.param(torch.int32, id="int32"),
        pytest.param(torch.int64, id="int64"),
        pytest.param(torch.float16, id="float16"),
        pytest.param(torch.bfloat16, id="bfloat16"),
        pytest.param(torch.float32, id="float32"),
        pytest.param(torch.float64, id="float64"),
    ],
)
def test_empty_cpu_input_preserves_shape_and_dtype(dtype: torch.dtype) -> None:
    """A zero-byte CPU tensor may have a null data pointer and must still
    cross the compiled boundary with its shape and dtype intact."""
    model = BoundaryNoopModel()
    compiled = torch.compile(model, backend=luminal_backend, fullgraph=True)

    x = torch.empty((1, 0, 3), dtype=dtype)
    expected = model(x)
    actual = compiled(x)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)


def test_empty_cpu_weight_preserves_shape_and_dtype() -> None:
    """Zero-byte registered weights use the same null-pointer contract as
    runtime inputs."""
    model = EmptyWeightModel()
    compiled = torch.compile(model, backend=luminal_backend, fullgraph=True)

    x = torch.empty((0, 3), dtype=torch.float32)
    expected = model(x)
    actual = compiled(x)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)


def test_noncanonical_bool_storage_preserves_logical_values() -> None:
    """PyTorch interprets every nonzero bool-storage byte as true; stage that
    logical value through the reference runtime's canonical Bool8 carrier."""
    model = BoundaryNoopModel()
    compiled = torch.compile(model, backend=luminal_backend, fullgraph=True)
    x = torch.zeros(4, dtype=torch.bool)
    x.view(torch.uint8).copy_(torch.tensor([0, 2, 128, 1], dtype=torch.uint8))

    expected = model(x)
    actual = compiled(x)

    assert torch.equal(expected, torch.tensor([False, True, True, True]))
    assert torch.equal(actual, expected)


def test_cpu_input_rejects_non_bytes_payload(monkeypatch):
    """The compiler's staging boundary accepts owned bytes, never arbitrary
    host pointers."""
    from backend_test_utils import record_lowered_graphs
    from luminal_torch_reference_compiler import _luminal

    lowered = record_lowered_graphs(monkeypatch)
    compiled = torch.compile(BoundaryNoopModel(), backend=Compiler(), fullgraph=True)
    compiled(torch.ones(1))

    (program,) = lowered
    graph = _luminal.compile_graph(program.program_json())
    with pytest.raises(TypeError):
        graph.set_input(graph.input_names[0], None, [1])
