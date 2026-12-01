"""Serve a tiny Llama with vLLM on CPU and print what it generated as JSON.

usage: python serve_tiny.py <workdir> <compiled|eager>

The model is a two-layer Llama, so nothing is downloaded: vLLM's dummy
weights, then every parameter drawn again from a seeded normal
distribution. vLLM's dummy weights lie within 1e-3 of zero, which leaves the
next token all but uniform whatever attention computes; these do not.
``compiled`` compiles the model as the platform chooses (with ``LUMINAL_VLLM`` set, Luminal); ``eager`` runs it uncompiled.
The last line printed is ``{"attention": ..., "outputs": [{"tokens":
[...], "logprobs": [...]}, ...]}``: the class of the attention
implementation vLLM chose, and one entry per prompt, each generated token
and its log probability.
"""

import json
import os
import sys
from pathlib import Path

CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    # CPU attention takes head sizes from 32 up.
    "head_dim": 32,
    "vocab_size": 1024,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "torch_dtype": "float32",
    "attention_bias": False,
    "mlp_bias": False,
}
PROMPTS = [[1, 5, 17, 42, 100], [1, 7, 9]]


def _initialize(model):
    """Draw every parameter again, in name order, from one seeded generator,
    and report the attention implementation."""
    import torch

    generator = torch.Generator().manual_seed(0)
    for _, param in sorted(model.named_parameters()):
        drawn = torch.randn(param.shape, generator=generator, dtype=torch.float32)
        param.data.copy_(drawn * 0.2)
    attention = next(
        m for m in model.modules() if hasattr(m, "impl") and hasattr(m, "kv_cache")
    )
    return type(attention.impl).__name__


def main(workdir: str, how: str) -> None:
    import vllm._cpu_ops
    from vllm import LLM, SamplingParams

    # A linear layer reads its weight, not a copy oneDNN prepacked at load,
    # so the weights drawn after loading are the ones every run uses. The
    # engine runs in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0).
    vllm._cpu_ops._supports_onednn = False

    model = Path(workdir, "tiny_llama")
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text(json.dumps(CONFIG))
    llm = LLM(
        model=str(model),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=128,
        # CPU attention takes blocks of a multiple of 32 tokens.
        block_size=32,
        max_num_seqs=4,
        max_num_batched_tokens=128,
        # The cache the model needs (4 sequences of 128 tokens is 16 blocks
        # of 32), with room: every write to it is a write to a graph input,
        # and vLLM's CPU default (VLLM_CPU_KVCACHE_SPACE, in GiB, which
        # overrides this) is 512 MB a layer.
        kv_cache_memory_bytes=4 * 1024**2,
        enforce_eager=how == "eager",
        seed=0,
    )
    (attention,) = llm.apply_model(_initialize)
    params = SamplingParams(
        max_tokens=8, temperature=0.0, ignore_eos=True, detokenize=False, logprobs=1
    )
    outputs = llm.generate([{"prompt_token_ids": p} for p in PROMPTS], params)
    result = []
    for output in outputs:
        completion = output.outputs[0]
        result.append(
            {
                "tokens": list(completion.token_ids),
                "logprobs": [
                    step[token].logprob
                    for step, token in zip(completion.logprobs, completion.token_ids)
                ],
            }
        )
    print(json.dumps({"attention": attention, "outputs": result}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
    # vLLM's in-process engine can leave threads behind at exit.
    os._exit(0)
