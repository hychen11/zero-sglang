"""KV memory pools (S5) -- 👤 OWNER-WRITTEN. Agents must not implement the bodies.

Upstream: ``sglang/srt/mem_cache/memory_pool.py`` (``ReqToTokenPool``, ``KVCache``,
``MHATokenToKVPool``). Two-level indirection, exactly as in SGLang::

    req_to_token[req_pool_idx, position]  ->  KV slot id  ->  k_buffer[layer][slot], v_buffer[layer][slot]

Red tests: ``tests/mem_cache/test_memory_pool.py`` (``pytest --run-kv``).

Contracts the rest of the code (attention backend, ModelRunner, tests) relies on:

* ``ReqToTokenPool.req_to_token`` is a ``[size, max_context_len]`` **int64** tensor on
  ``device`` (upstream uses int32; int64 here so a row can be handed to the radix tree as
  ``req.kv_indices`` without casts). Row ids are ``0 .. size-1``.
* ``alloc`` never returns a row that is already allocated; ``free`` makes it reusable.
* KV slot ids run ``0 .. size + page_size - 1``; slot 0 (the first page) is reserved as a
  dummy/padding slot and never handed out by the allocators. ``k_buffer[layer]`` /
  ``v_buffer[layer]`` are therefore ``[size + page_size, head_num, head_dim]``.
* ``set_kv_buffer(layer, loc, cache_k, cache_v)``: ``layer.layer_id`` selects the layer,
  ``loc`` is an int64 tensor ``[T]``, ``cache_k/v`` are ``[T, head_num, head_dim]`` (cast to
  the pool dtype if needed).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch

_TODO = "Stage 5: written by the owner (see ROADMAP.md)"


class ReqToTokenPool:
    """Maps (request row, token position) -> KV slot id."""

    def __init__(self, size: int, max_context_len: int, device: str | torch.device = "cpu") -> None:
        """Allocate ``req_to_token`` (zeros) and mark all ``size`` rows free.

        Attributes: ``size``, ``max_context_len``, ``device``, ``req_to_token``.
        """
        self.size = size
        self.max_context_len = max_context_len
        self.device = device
        self.req_to_token = torch.zeros(size, max_context_len, dtype=torch.long, device=device)
        self.free_slots = list(range(size))

    def available_size(self) -> int:
        """Number of free rows."""
        return len(self.free_slots)

    def alloc(self, need_size: int = 1) -> list[int] | None:
        """Take ``need_size`` free rows; ``None`` (and take nothing) if not enough."""
        if self.available_size() < need_size:
            return None
        res = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        return res

    def free(self, free_index: int | list[int]) -> None:
        """Return row(s) to the free list. Contents need not be cleared."""
        if isinstance(free_index, int):
            self.free_slots.append(free_index)
        else:
            self.free_slots.extend(free_index)

    def write(self, indices: Any, values: torch.Tensor) -> None:
        """``req_to_token[indices] = values`` (``indices`` is anything tensor indexing accepts,
        e.g. ``(row, slice(a, b))``)."""
        self.req_to_token[indices] = values

    def clear(self) -> None:
        """Mark every row free."""
        self.free_slots = list(range(self.size))


class KVCache(ABC):
    """Interface of a token-to-KV pool (upstream ``KVCache``)."""

    @abstractmethod
    def get_key_buffer(self, layer_id: int) -> torch.Tensor: ...

    @abstractmethod
    def get_value_buffer(self, layer_id: int) -> torch.Tensor: ...

    @abstractmethod
    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]: ...

    @abstractmethod
    def set_kv_buffer(
            self, layer: Any, loc: torch.Tensor, cache_k: torch.Tensor, cache_v: torch.Tensor
    ) -> None: ...


class MHATokenToKVPool(KVCache):
    """Per-layer K and V buffers indexed by KV slot id (multi-head / GQA attention)."""

    def __init__(
            self,
            size: int,
            page_size: int,
            dtype: torch.dtype,
            head_num: int,
            head_dim: int,
            layer_num: int,
            device: str | torch.device = "cpu",
    ) -> None:
        """Allocate ``layer_num`` K and V buffers of shape ``[size + page_size, head_num, head_dim]``.

        Attributes: ``size``, ``page_size``, ``dtype``, ``head_num``, ``head_dim``,
        ``layer_num``, ``device``, ``k_buffer`` (list), ``v_buffer`` (list).
        """
        self.size = size
        self.page_size = page_size
        self.dtype = dtype
        self.head_num = head_num
        self.head_dim = head_dim
        self.layer_num = layer_num
        self.device = device
        self.k_buffer = [torch.zeros(size + page_size, head_num, head_dim, dtype=dtype, device=device) for _ in
                         range(layer_num)]
        self.v_buffer = [torch.zeros(size + page_size, head_num, head_dim, dtype=dtype, device=device) for _ in
                         range(layer_num)]

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.k_buffer[layer_id]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.v_buffer[layer_id]

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_buffer[layer_id], self.v_buffer[layer_id]

    def set_kv_buffer(
            self, layer: Any, loc: torch.Tensor, cache_k: torch.Tensor, cache_v: torch.Tensor
    ) -> None:
        layer_id = layer.layer_id
        self.k_buffer[layer_id][loc] = cache_k.to(self.dtype)
        self.v_buffer[layer_id][loc] = cache_v.to(self.dtype)

    def get_kv_size_bytes(self) -> int:
        """Total bytes of all K and V buffers."""
        return kv_bytes_per_token(self.head_num, self.head_dim, self.layer_num, self.dtype) * (
                    self.size + self.page_size)


def kv_bytes_per_token(head_num: int, head_dim: int, layer_num: int, dtype: torch.dtype) -> int:
    """Bytes one token's K+V take across all layers (used by memory profiling). Agent helper."""
    return 2 * head_num * head_dim * layer_num * torch.empty((), dtype=dtype).element_size()
