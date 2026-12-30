# Metal chat

This application runs on macOS with a Metal-capable GPU. It owns its runtime bindings,
device allocations, and explicit uploads/readbacks in `src/backend.rs` and
`src/memory.rs`. Executables borrow that memory per call.

```sh
cargo run --release -p llm_chat_metal -- \
  --model qwen3 --checkpoint /path/to/Qwen3-0.6B-f16
cargo test -p llm_chat_metal
```

The checkpoint must be stored in F16 or F32. The Metal backend has no BF16 type, so
the default Hugging Face repositories, which are all BF16, do not run here.

See the [shared application guide](../llm_chat/README.md) for models,
checkpoint formats, options, and session behavior.
