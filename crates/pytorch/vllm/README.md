# vLLM with Luminal (example)

An example of vLLM 0.34 compiling a whole model with Luminal's CUDA backend,
attention included, through vLLM's own plugin entry points. It is meant to
move to its own repository later.

## How it fits together

vLLM compiles a model with the `torch.compile` backend that
`compilation_config.backend` names. Two things stand in the way of handing it
Luminal, and the platform plugin changes both:

- **Attention is opaque.** vLLM's CUDA platform makes attention one custom op
  (`vllm.unified_attention_with_output`) that finds its KV cache and metadata
  in vLLM's per-step forward context, which no compiler sees into. A platform
  whose `opaque_attention_op()` is False has vLLM call attention directly
  instead, so Dynamo traces it. The attention backend here,
  [`luminal_vllm.attention`](python/luminal_vllm/attention.py), is plain
  PyTorch: the KV cache and the step's metadata are graph inputs, the cache
  update is an `index_copy_` by slot, and attention is a gather, two matrix
  products, a mask and a softmax. The paged addressing is worked out on the
  host when vLLM builds the step's metadata.
- **The platform picks the compiler.** The plugin's CUDA platform compiles
  with the Luminal CUDA backend ([`luminal_vllm.backend`](python/luminal_vllm/backend.py))
  in vLLM's `STOCK_TORCH_COMPILE` mode: plain `torch.compile` of the model,
  with its guards. vLLM's profiling run has no attention metadata, and the
  guards compile the model again for the first step that has. The backend
  bounds each dimension torch left unbounded by vLLM's
  `max_num_batched_tokens`: the CUDA backend plans memory for each
  dimension's largest size.

The model is kept to operations Luminal translates: vLLM's own fused
operations are off (`custom_ops = ["none"]`). No CUDA graphs are captured:
the Luminal CUDA runtime does not run inside a capture yet.

The plugin is two entry points, in [`platform.py`](python/luminal_vllm/platform.py):
`vllm.platform_plugins` (the platform) and `vllm.general_plugins` (registers
the attention backend in every vLLM process). Both are inactive unless
`LUMINAL_VLLM=cuda_lite`.

## Running it

```sh
./setup.sh      # .venv: vLLM 0.34 and PyTorch 2.14.0 (CUDA 13 builds) + this repository's CUDA backend
source env.sh
LUMINAL_VLLM=cuda_lite .venv/bin/python -I tests/serve_tiny.py /tmp/tiny compiled
.venv/bin/python -m pytest -m "not slow"   # the attention, against vLLM's own
.venv/bin/python -m pytest -m slow         # the whole model through Luminal
```

vLLM 0.34 publishes CUDA 13 builds only, which need an NVIDIA driver of 580
or later. On an older data-center driver (570 and up), `setup.sh` fetches
NVIDIA's CUDA 13.0 forward-compatibility driver library into `.compat`
without installing anything, and `env.sh` puts it first on
`LD_LIBRARY_PATH`.

## Limits

- The attention backend supports decoder self-attention: causal, without
  ALiBi, sliding windows, logit soft-capping or sinks, with an unquantized
  cache. It refuses the rest by name. Each token gathers every position up
  to `max_model_len`.
- Starting the engine compiles the model several times (four for the tiny
  model in the tests, about 90 s in all): vLLM's profiling run and warmup
  steps each fail a guard of the graphs before them until torch makes the
  token count dynamic. Each compile searches on its own, and nothing is
  cached between processes yet. Generation then runs without compiling.
