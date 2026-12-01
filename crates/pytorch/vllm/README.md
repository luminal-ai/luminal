# vLLM with Luminal (example)

An example of vLLM 0.34 compiling a whole model with Luminal, attention
included, through vLLM's own plugin entry points. It runs vLLM's CPU build
with the reference backend; it is meant to move to its own repository later.

## How it fits together

vLLM compiles a model with the `torch.compile` backend that
`compilation_config.backend` names. Two things stand in the way of handing it
Luminal, and the platform plugin changes both:

- **Attention is opaque.** vLLM's CPU and CUDA platforms make attention one
  custom op (`vllm.unified_attention_with_output`) that finds its KV cache and
  metadata in vLLM's per-step forward context, which no compiler sees into.
  A platform whose `opaque_attention_op()` is False has vLLM call attention
  directly instead, so Dynamo traces it. The attention backend here,
  [`luminal_vllm.attention`](python/luminal_vllm/attention.py), is plain
  PyTorch: the KV cache and the step's metadata are graph inputs, the cache
  update is an `index_copy_` by slot, and attention is a gather, two matrix
  products, a mask and a softmax. The paged addressing is worked out on the
  host when vLLM builds the step's metadata.
- **The CPU platform picks the compiler.** It always compiles with Inductor.
  The plugin's platform compiles with a Luminal backend
  ([`luminal_vllm.backend`](python/luminal_vllm/backend.py)) in vLLM's
  `STOCK_TORCH_COMPILE` mode: plain `torch.compile` of the model, with its
  guards. vLLM's profiling run has no attention metadata, and the guards
  compile the model again for the first step that has.

The model is kept to operations Luminal translates: vLLM's own fused
operations are off (`custom_ops = ["none"]`), and a linear layer is
`torch.nn.functional.linear` rather than oneDNN's prepacked matmul, whose
weight the graph cannot see.

The plugin is two entry points, in [`platform.py`](python/luminal_vllm/platform.py):
`vllm.platform_plugins` (the platform) and `vllm.general_plugins` (registers
the attention backend and turns oneDNN linears off in every vLLM process).
Both are inactive unless `LUMINAL_VLLM` names a Luminal backend; today that is
`reference`.

## Running it

```sh
./setup.sh   # .venv: vLLM 0.34 and PyTorch 2.14.0 (CPU builds) + this repository's reference backend
LUMINAL_VLLM=reference VLLM_ENABLE_V1_MULTIPROCESSING=0 HF_HUB_OFFLINE=1 \
  .venv/bin/python -I tests/serve_tiny.py /tmp/tiny compiled
uv run --no-sync pytest -m "not slow"   # attention against vLLM's
uv run --no-sync pytest -m slow         # the whole model through Luminal
```

`VLLM_ENABLE_V1_MULTIPROCESSING=0` runs vLLM's engine in the calling process:
this machine's `/dev/shm` is too small for the queues between processes.

## Limits

- CPU only. vLLM 0.34 publishes CUDA 13 builds only, which need an NVIDIA
  driver of 580 or later.
- The attention backend supports decoder self-attention: causal, without
  ALiBi, sliding windows, logit soft-capping or sinks, with an unquantized
  cache. It refuses the rest by name.
- Each new token count before the first recompile, and the profiling run,
  is its own compile and search; nothing is cached between processes yet.
