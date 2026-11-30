"""Public compiler configuration reaches AOT and the native reference search."""

import logging

import pytest
import torch
from backend_test_utils import compiled_graphs
from luminal_torch_reference_compiler import Compiler


class Model(torch.nn.Module):
    def forward(self, x):
        return x.sin() + x


@pytest.fixture(autouse=True)
def isolated_compiler(monkeypatch):
    monkeypatch.delenv("SEARCH_LOG", raising=False)
    monkeypatch.delenv("LUMINAL_LOG", raising=False)
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("logged", [False, True])
def test_search_progress_is_logged_under_luminal(logged, capfd, caplog):
    """The search streams its progress as records on ``luminal.search``,
    which ``TORCH_LOGS=luminal`` switches on: the baseline, then a summary.
    Switched off, nothing of it is formatted or printed."""
    if logged:
        caplog.set_level(logging.INFO, logger="luminal")
    graphs = compiled_graphs(caplog)
    model = Model().eval()
    x = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    compiled = torch.compile(model, backend=Compiler(), fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), model(x))
    assert graphs
    assert graphs[0]["ops"]

    search = [r.getMessage() for r in caplog.records if r.name == "luminal.search"]
    if logged:
        assert search[0].startswith("baseline "), search
        assert search[-1].startswith("finished: "), search
    else:
        assert search == []
        assert "baseline" not in capfd.readouterr().err


def test_only_compiler_is_public():
    import luminal_torch_reference_compiler

    assert luminal_torch_reference_compiler.__all__ == ["Compiler"]
    assert not callable(luminal_torch_reference_compiler)
    for removed in (
        "compile_model",
        "compile",
        "register_backend",
        "ReferenceAOTBackend",
    ):
        assert not hasattr(luminal_torch_reference_compiler, removed)


def test_compiler_memory_budget_reaches_search():
    compiled = torch.compile(
        Model(), backend=Compiler(memory_budget_bytes=0), fullgraph=True
    )
    with pytest.raises(RuntimeError, match="live memory budget exceeded"):
        compiled(torch.ones(2, 2))


@pytest.mark.parametrize(
    "options",
    [
        {"search_iterations": 0},
        {"memory_budget_bytes": -1},
        {"max_intermediate_bytes": -1},
    ],
)
def test_invalid_compiler_options(options):
    with pytest.raises(ValueError):
        Compiler(**options)
