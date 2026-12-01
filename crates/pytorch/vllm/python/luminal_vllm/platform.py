"""The vLLM platform that compiles the whole model with Luminal.

vLLM compiles a whole model with the ``torch.compile`` backend that
``compilation_config.backend`` names. vLLM's CPU platform always compiles
with Inductor, and it makes attention one opaque custom op that finds its
KV cache and metadata in vLLM's per-step forward context, which no compiler
sees into. A platform plugin (entry point ``luminal`` in
``vllm.platform_plugins``) supplies a CPU platform that instead

- compiles with a Luminal backend (``luminal_vllm.backend``), in vLLM's
  ``STOCK_TORCH_COMPILE`` mode: plain ``torch.compile`` of the model, with
  its guards. vLLM's profiling run has no attention to trace, and the
  guards compile the model again for the first step that has;
- has vLLM call attention directly (``opaque_attention_op`` is False), so
  Dynamo traces it, with the attention backend written in plain PyTorch
  (``luminal_vllm.attention``): the cache and the step's metadata are graph
  inputs and attention compiles with the rest of the model;
- keeps the model to plain PyTorch operations, which Luminal translates:
  vLLM's own operations are off (``custom_ops = ["none"]``), and a linear
  layer is ``torch.nn.functional.linear`` rather than oneDNN's prepacked
  matmul, whose weight the graph cannot see (``load_general``, which vLLM
  runs in every process that loads a model).

It is active only when ``LUMINAL_VLLM`` names a Luminal backend; an active
out-of-tree platform replaces the one vLLM detects. ``LUMINAL_VLLM=reference``
is the CPU platform with the reference backend.
"""

import os

BACKEND_ENV = "LUMINAL_VLLM"
ATTENTION_BACKEND = "luminal_vllm.attention.LuminalAttentionBackend"

_PLATFORMS = {"reference": "luminal_vllm.platform.LuminalCpuPlatform"}


def _backend() -> str | None:
    backend = os.environ.get(BACKEND_ENV) or None
    if backend is not None and backend not in _PLATFORMS:
        raise ValueError(
            f"{BACKEND_ENV}={backend!r} names no Luminal vLLM platform; "
            f"one of {sorted(_PLATFORMS)}"
        )
    return backend


def register() -> str | None:
    """The ``vllm.platform_plugins`` entry point: the platform's qualified
    name, or None to leave vLLM's own. vLLM calls it more than once."""
    backend = _backend()
    return None if backend is None else _PLATFORMS[backend]


def load_general() -> None:
    """The ``vllm.general_plugins`` entry point, run in every vLLM process
    before it loads a model."""
    if _backend() is None:
        return
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    register_backend(AttentionBackendEnum.CUSTOM, ATTENTION_BACKEND)
    if _backend() == "reference":
        import vllm._cpu_ops

        vllm._cpu_ops._supports_onednn = False


def _cpu_platform():
    # vLLM imports this module while it resolves the platform, so nothing of
    # vLLM's is imported here at module level.
    from vllm.platforms.cpu import CpuPlatform

    class LuminalCpuPlatform(CpuPlatform):
        @classmethod
        def opaque_attention_op(cls) -> bool:
            return False

        @classmethod
        def get_attn_backend_cls(
            cls, selected_backend, attn_selector_config, num_heads=None
        ):
            return ATTENTION_BACKEND

        @classmethod
        def check_and_update_config(cls, vllm_config) -> None:
            from vllm.config import CompilationMode

            compilation = vllm_config.compilation_config
            requested = compilation.mode
            super().check_and_update_config(vllm_config)
            if requested in (
                CompilationMode.VLLM_COMPILE,
                CompilationMode.STOCK_TORCH_COMPILE,
                CompilationMode.DYNAMO_TRACE_ONCE,
            ):
                compilation.mode = CompilationMode.STOCK_TORCH_COMPILE
                compilation.backend = "luminal_vllm.backend.reference"
                compilation.custom_ops = ["none"]

    LuminalCpuPlatform.__module__ = __name__
    LuminalCpuPlatform.__qualname__ = "LuminalCpuPlatform"
    return LuminalCpuPlatform


def __getattr__(name):
    if name == "LuminalCpuPlatform":
        platform = _cpu_platform()
        globals()[name] = platform
        return platform
    raise AttributeError(name)
