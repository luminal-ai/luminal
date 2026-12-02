"""Luminal's logs and artifacts, switched by torch's own ``TORCH_LOGS``.

Torch reads ``TORCH_LOGS`` once, at the end of ``import torch``, and refuses
a name it does not know. Just before that it calls every ``torch.backends``
entry point. This package's (``register``) names Luminal's logs and
artifacts there, so ``TORCH_LOGS`` takes them as it takes torch's own:

- ``TORCH_LOGS=luminal`` (``+luminal`` for debug): what every backend
  shares, such as the line each compiled graph logs and search progress.
- ``TORCH_LOGS=luminal_reference``, ``luminal_cuda_lite``: one backend's
  compiler and runtime.
- ``TORCH_LOGS=luminal_llir`` and the other ``ARTIFACTS``: one named dump
  per compiled graph, written only when named. ``TORCH_TRACE=<dir>`` also
  writes them into torch's structured trace, under the graph's compile id.

Code logs to ``logging.getLogger(__name__)``: each name above stands for the
loggers ``LOGS`` lists. A name also covers the Rust crate it is named after
(``luminal`` is the core), which is where Rust's log targets land in Python.

``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` switches torch's entry points off.
``TORCH_LOGS`` then refuses these names at ``import torch``. This module also
registers them when it is imported, which every compiler does, so
``torch._logging.set_logs(modules={"luminal": logging.INFO})`` takes them.
"""

import logging
from collections.abc import Callable, Mapping, Sequence

log = logging.getLogger(__name__)

# Each ``TORCH_LOGS`` name, and the loggers it switches.
LOGS = {
    # `luminal_pytorch_utils` is the Rust crate every backend's frontend
    # shares: its log targets are the shared frontend's.
    "luminal": ["luminal", "luminal_torch_common", "luminal_pytorch_utils"],
    "luminal_reference": [
        "luminal_reference",
        "luminal_torch_reference_compiler",
        "luminal_torch_reference_runtime",
    ],
    "luminal_cuda_lite": [
        "luminal_cuda_lite",
        "luminal_torch_cuda_lite_compiler",
        "luminal_torch_cuda_lite_runtime",
    ],
}

# Each artifact, and what it holds. An artifact is written only when
# ``TORCH_LOGS`` names it: ``+luminal`` alone does not.
ARTIFACTS = {
    "luminal_hlir": "The HLIR graph each compiled ATen graph translates to.",
    "luminal_egraph": "The e-graph search explores for each compiled graph.",
    "luminal_llir": "The LLIR graph search chooses for each compiled graph.",
}


def register() -> None:
    """Name Luminal's logs and artifacts in torch's log registry.

    This is the ``torch.backends`` entry point, so it runs inside
    ``import torch``, before torch reads ``TORCH_LOGS``. It touches nothing
    but the registry."""
    from torch._logging._internal import register_artifact, register_log

    for name, loggers in LOGS.items():
        register_log(name, loggers)
    for name, description in ARTIFACTS.items():
        register_artifact(name, description, off_by_default=True)


def wanted(name: str) -> bool:
    """Whether artifact ``name`` is written anywhere: ``TORCH_LOGS`` names
    it, or ``TORCH_TRACE`` is set. A compiler that has to keep something
    alive to render an artifact asks this first."""
    from torch._logging._internal import log_state

    if name not in ARTIFACTS:
        raise ValueError(f"{name!r} is not one of Luminal's artifacts")
    return log_state.is_artifact_enabled(name) or _tracing()


def artifact(name: str, render: Callable[[], str]) -> None:
    """Write artifact ``name`` for the graph being compiled: to its log when
    ``TORCH_LOGS`` names it, and to torch's structured trace when
    ``TORCH_TRACE`` is set. ``render`` runs at most once, and only if one
    of them takes the artifact."""
    from torch._logging import getArtifactLogger
    from torch._logging._internal import log_state, trace_structured_artifact

    if not wanted(name):
        return

    rendered: list[str] = []

    def text() -> str:
        if not rendered:
            rendered.append(render())
        return rendered[0]

    if log_state.is_artifact_enabled(name):
        getArtifactLogger(__name__, name).debug("%s", text())
    if _tracing():
        trace_structured_artifact(name, "string", payload_fn=text)


def searched_graph(graph) -> None:
    """Write the artifacts of a graph a compiler has searched. ``graph`` is
    the backend's compile-side graph, searched with
    ``keep_egraph=wanted("luminal_egraph")`` so that the e-graph is kept
    exactly when it is written. Every backend writes them through here. A
    graph compiled without a search (one that communicates) has no e-graph
    (``has_egraph``), and writes none."""
    artifact("luminal_hlir", graph.render_hlir)
    if getattr(graph, "has_egraph", True):
        artifact("luminal_egraph", graph.render_egraph)
    artifact("luminal_llir", graph.render_llir)


def compiled_graph(
    backend: str,
    phase: str,
    ops: Sequence[str],
    dimensions: Mapping[str, tuple[int, int | None]],
    seconds: float | None,
) -> None:
    """Log the line a compiled AOT graph writes: one per graph, at INFO,
    under ``TORCH_LOGS=luminal``. Every backend logs it through here, so
    every backend's line reads the same.

    ``backend`` is the backend's short name (``reference``, ``cuda_lite``)
    and ``phase`` the AOT phase (``forward``, ``backward``, ``inference``).
    ``ops`` holds the ATen target of each of the graph's calls, and
    ``dimensions`` the range ``(min, max)`` of each of its dimensions, by
    symbol name, with ``max`` ``None`` when torch gave it no upper bound.
    ``seconds`` is the search's wall time, or ``None`` for a graph that
    computes nothing and is not searched: it only forwards arguments, sizes
    and constants, and its ``ops`` and ``dimensions`` are empty.

    The record carries the same facts as values, so a reader does not parse
    the line: its ``luminal_graph`` attribute is a dict with ``backend``,
    ``phase``, ``ops`` (a tuple) and ``dimensions`` (a dict, in the order
    given).
    """
    if not log.isEnabledFor(logging.INFO):
        return
    facts = {
        "backend": backend,
        "phase": phase,
        "ops": tuple(ops),
        "dimensions": dict(dimensions),
    }
    extra = {"luminal_graph": facts}
    if seconds is None:
        log.info(
            "%s: the %s graph computes nothing; it only forwards arguments, "
            "sizes and constants",
            backend,
            phase,
            extra=extra,
        )
        return
    count = len(facts["ops"])
    details = [f"{count} op" if count == 1 else f"{count} ops"]
    details += [
        f"{name} >= {low}" if high is None else f"{name} in [{low}, {high}]"
        for name, (low, high) in facts["dimensions"].items()
    ] or ["static shapes"]
    details.append(f"searched in {seconds:.2f} s")
    log.info(
        "%s compiled the %s graph: %s",
        backend,
        phase,
        ", ".join(details),
        extra=extra,
    )


def _tracing() -> bool:
    """Whether torch is writing a structured trace (``TORCH_TRACE``).

    Torch always installs a lazy trace handler, and one with no directory
    removes itself on its first record without writing. Asking the handlers
    first keeps an artifact from being rendered for a trace nobody writes."""
    from torch._logging._internal import LazyTraceHandler, trace_log

    return any(
        not (isinstance(handler, LazyTraceHandler) and handler.root_dir is None)
        for handler in trace_log.handlers
    )


# Registered on import as well as by the entry point, so that the names
# exist when torch's entry points are switched off. Registering twice
# changes nothing.
register()
