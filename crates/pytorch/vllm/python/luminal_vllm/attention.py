"""A vLLM attention backend in plain PyTorch, for a compiler to trace.

vLLM's own backends call kernels a compiler cannot see into. With the
platform's ``opaque_attention_op()`` False, vLLM calls the backend directly
inside the model's forward, so Dynamo traces it: the KV cache and this
backend's metadata become graph inputs, and attention is ordinary graph
operations a Luminal backend compiles with the rest of the model.

The paged addressing is worked out on the host, when vLLM builds a step's
metadata (``LuminalAttentionMetadataBuilder.build``): for each token, the
cache slot of every key position it may read and whether it may read it.
What runs in the graph is a gather, two matrix products, a mask and a
softmax, and the cache update is one ``index_copy_`` by slot.

The cache of a layer is laid out ``[blocks, block_size, kv_heads, 2 *
head_size]`` (``KVCacheLayout.LBNHC``), a key and its value side by side, so
it flattens to one row per slot.

Supported: decoder self-attention, causal, without ALiBi, sliding windows,
logit soft-capping or attention sinks, and an unquantized cache.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.kv_cache_layout import KVCacheLayout


class LuminalAttentionBackend(AttentionBackend):
    forward_includes_kv_cache_update: bool = False

    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]
    supported_kv_cache_dtypes: ClassVar[list] = ["auto"]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list:
        return [MultipleOf(1)]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC,)

    @staticmethod
    def get_name() -> str:
        # The name vLLM registers a third-party backend under.
        return "CUSTOM"

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @staticmethod
    def get_impl_cls() -> type["LuminalAttentionImpl"]:
        return LuminalAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["LuminalAttentionMetadataBuilder"]:
        return LuminalAttentionMetadataBuilder


@dataclass
class LuminalAttentionMetadata:
    """One step's attention, as tensors only: Dynamo guards on a Python
    value it reads, and would compile again whenever one changed.

    ``key_slots[t, j]`` is the cache slot of key position ``j`` of token
    ``t``'s sequence, and ``key_mask[t, j]`` whether token ``t`` reads it:
    ``j`` is at or before the token's own position. A row has one entry per
    position a sequence can have, so its length does not change from step
    to step."""

    key_slots: torch.Tensor
    key_mask: torch.Tensor


class LuminalAttentionMetadataBuilder(
    AttentionMetadataBuilder[LuminalAttentionMetadata]
):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.block_size = kv_cache_spec.block_size

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> LuminalAttentionMetadata:
        meta = common_attn_metadata
        device = meta.block_table_tensor.device
        starts = meta.query_start_loc_cpu.to(torch.int64)
        query_lens = starts[1:] - starts[:-1]
        num_reqs = query_lens.shape[0]
        tokens = int(starts[-1])
        seq_lens = meta.seq_lens.to("cpu", torch.int64)[:num_reqs]

        # The request and the position of each token.
        token_req = torch.repeat_interleave(torch.arange(num_reqs), query_lens)
        index_in_query = torch.arange(tokens) - starts[token_req]
        position = seq_lens[token_req] - query_lens[token_req] + index_in_query

        # Every position a sequence can have, and where each one is stored.
        block_table = meta.block_table_tensor.to("cpu", torch.int64)
        key_positions = torch.arange(block_table.shape[1] * self.block_size)
        blocks = block_table[token_req][:, key_positions // self.block_size]
        key_slots = blocks * self.block_size + key_positions % self.block_size
        key_mask = key_positions[None, :] <= position[:, None]
        # Rows for the padding tokens vLLM runs after the scheduled ones
        # (its slot mapping covers them): each reads the null block's first
        # slot, unmasked, so its softmax is defined; its output is unused.
        padding = meta.slot_mapping.shape[0] - tokens
        if padding > 0:
            key_slots = torch.cat(
                [key_slots, key_slots.new_zeros(padding, key_slots.shape[1])]
            )
            pad_mask = key_mask.new_zeros(padding, key_mask.shape[1])
            pad_mask[:, 0] = True
            key_mask = torch.cat([key_mask, pad_mask])
        return LuminalAttentionMetadata(
            key_slots=key_slots.to(device), key_mask=key_mask.to(device)
        )


class LuminalAttentionImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        unsupported = {
            "ALiBi": alibi_slopes is not None,
            "a sliding window": sliding_window is not None,
            "logit soft-capping": bool(logits_soft_cap),
            "attention sinks": sinks is not None,
            "a quantized KV cache": kv_cache_dtype != "auto",
            "attention other than decoder self-attention": attn_type
            != AttentionType.DECODER,
            "a shared KV cache": kv_sharing_target_layer_name is not None,
        }
        refused = [name for name, used in unsupported.items() if used]
        if refused:
            raise NotImplementedError(
                f"the Luminal attention backend does not support {', '.join(refused)}"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = None

    def _slots(self, kv_cache: torch.Tensor) -> torch.Tensor:
        """The layer's cache as one row per slot, ``[slots, kv_heads, 2 *
        head_size]``: a view, so a write lands in the cache."""
        blocks, heads, block_size, width = kv_cache.shape
        return kv_cache.permute(0, 2, 1, 3).view(blocks * block_size, heads, width)

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping) -> None:
        """Write each token's key and value at its slot. vLLM gives a padding
        token the slot -1, which its own kernels skip; here it writes into
        vLLM's null block (block 0), which no request owns and attention
        reads only masked."""
        tokens = key.shape[0]
        slots = slot_mapping[:tokens]
        slots = torch.where(slots >= 0, slots, torch.zeros_like(slots))
        rows = torch.cat(
            [
                key.view(tokens, self.num_kv_heads, self.head_size),
                value.view(tokens, self.num_kv_heads, self.head_size),
            ],
            dim=-1,
        )
        self._slots(kv_cache).index_copy_(0, slots, rows)

    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: LuminalAttentionMetadata | None,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None
        if attn_metadata is None:
            # vLLM's profiling run, which has no cache to read.
            return output.fill_(0)
        tokens = query.shape[0]
        q = query.view(tokens, self.num_heads, self.head_size)
        # [tokens, positions, kv_heads, 2 * head_size]
        kv = self._slots(kv_cache)[attn_metadata.key_slots]
        k, v = kv.split(self.head_size, dim=-1)
        group = self.num_heads // self.num_kv_heads
        if group > 1:
            k = k.repeat_interleave(group, dim=2)
            v = v.repeat_interleave(group, dim=2)
        scores = torch.einsum("thd,tphd->thp", q, k) * self.scale
        scores = scores.masked_fill(~attn_metadata.key_mask[:, None, :], float("-inf"))
        attended = torch.einsum("thp,tphd->thd", scores.softmax(dim=-1), v)
        output.view(tokens, -1).copy_(attended.reshape(tokens, -1))
        return output
