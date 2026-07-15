"""A compact vLLM-style paged KV cache with an explicit logical block table."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..config import QwenConfig


@dataclass
class PagedKVCache:
    """Own all layer caches and request-to-physical-page mappings on the GPU."""

    key_storage: Tensor
    value_storage: Tensor
    block_table: Tensor
    context_lens: Tensor
    page_size: int
    max_seq_len: int

    @property
    def batch_size(self) -> int:
        """Return the number of independent request rows in the block table."""
        return self.block_table.size(0)

    @property
    def key(self) -> Tensor:
        """Return all key-cache layers without copying storage."""
        return self.key_storage

    @property
    def value(self) -> Tensor:
        """Return all value-cache layers without copying storage."""
        return self.value_storage

    def layer(self, layer_index: int) -> tuple[Tensor, Tensor]:
        """Return mutable key and value pages for one decoder layer."""
        return self.key_storage[layer_index], self.value_storage[layer_index]

    def reset(self) -> None:
        """Reset request lengths; stale pages are ignored and need not be zeroed."""
        self.context_lens.zero_()

    @classmethod
    def allocate(
        cls,
        config: QwenConfig,
        batch_size: int,
        max_seq_len: int,
        page_size: int = 16,
        device: torch.device | str = "cuda",
    ) -> "PagedKVCache":
        """Allocate one contiguous cache and sequential pages for each request."""
        if max_seq_len > config.max_position_embeddings:
            raise ValueError("max_seq_len exceeds the checkpoint's RoPE table")
        if page_size <= 0 or max_seq_len <= 0 or batch_size <= 0:
            raise ValueError("batch_size, max_seq_len and page_size must be positive")
        pages_per_request = (max_seq_len + page_size - 1) // page_size
        total_pages = batch_size * pages_per_request
        element_size = torch.empty((), dtype=config.torch_dtype).element_size()
        vector_width = 16 // element_size
        key_storage = torch.empty(
            (
                config.num_hidden_layers,
                total_pages,
                config.num_key_value_heads,
                config.head_dim // vector_width,
                page_size,
                vector_width,
            ),
            dtype=config.torch_dtype,
            device=device,
        )
        value_storage = torch.empty(
            (
                config.num_hidden_layers,
                total_pages,
                config.num_key_value_heads,
                config.head_dim,
                page_size,
            ),
            dtype=config.torch_dtype,
            device=device,
        )
        block_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
            batch_size, pages_per_request
        )
        context_lens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        return cls(
            key_storage,
            value_storage,
            block_table,
            context_lens,
            page_size,
            max_seq_len,
        )
