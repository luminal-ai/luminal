"""The ``torch.compile`` backend vLLM compiles a whole model with.

In vLLM's whole-model modes ``compilation_config.backend`` is a
``torch.compile`` backend, named by its qualified name. This one is the
Luminal CUDA backend's ``Compiler``, which returns the graph as torch's
``SerializableCallable``.
"""

import torch

# The most tokens vLLM runs in a step, as the platform last configured it
# (``platform.LuminalCudaPlatform``); vLLM's own current config wins.
max_num_batched_tokens: int | None = None


def cuda_lite(gm, example_inputs):
    """The CUDA backend."""
    from luminal_torch_cuda_lite_compiler import Compiler

    _bound_token_dimensions(gm)
    return Compiler()(gm, example_inputs)


def _bound_token_dimensions(gm) -> None:
    """State the largest size of each dimension torch left unbounded.

    The CUDA backend plans a program's memory for the largest size of each
    dimension, and refuses one that has none. In vLLM's whole-model mode the
    dimensions are torch's automatic dynamic ones, with no maximum, and vLLM
    creates the inputs, so nobody declares one on them. But vLLM never runs
    more than ``max_num_batched_tokens`` tokens in a step: every dimension of
    the model's graph that grows with the step (the tokens, their slots and
    positions) is bounded by it. The bound is a fact in torch's shape
    environment, so the graph's guards check it: a call past it fails them,
    and the graph torch traces for it is refused here, by name.
    """
    from vllm.config import get_current_vllm_config_or_none
    from torch.utils._sympy.numbers import int_oo

    config = get_current_vllm_config_or_none()
    limit = (
        config.scheduler_config.max_num_batched_tokens
        if config
        else max_num_batched_tokens
    )
    if limit is None:
        raise RuntimeError(
            "the Luminal vLLM backend compiled outside a vLLM engine: it bounds the "
            "model's dimensions by vLLM's max_num_batched_tokens"
        )
    for node in gm.graph.nodes:
        value = node.meta.get("example_value") if node.op == "placeholder" else None
        sizes = [value] if isinstance(value, torch.SymInt) else []
        if isinstance(value, torch.Tensor):
            sizes = [d for d in value.shape if isinstance(d, torch.SymInt)]
        for size in sizes:
            env = size.node.shape_env
            for symbol in size.node.expr.free_symbols:
                traced = env.backed_var_to_val.get(symbol)
                if traced is not None and traced > limit:
                    raise RuntimeError(
                        f"{node.name}: dimension {symbol} is {traced} in the call this "
                        f"graph was traced for, past vLLM's max_num_batched_tokens "
                        f"({limit}), which bounds it"
                    )
                bounds = env.var_to_range[symbol]
                if bounds.upper is int_oo or bounds.upper > limit:
                    env.constrain_symbol_range(symbol, int(bounds.lower), limit)
