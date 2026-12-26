"""Prefix cache that shares nothing (S5) -- 👤 OWNER-WRITTEN.

Upstream: ``sglang/srt/mem_cache/chunk_cache.py::ChunkCache`` (what ``--disable-radix-cache``
selects; mini-sglang ``--cache naive``). Same interface as ``RadixCache`` so the scheduler
never branches on the cache type.

Red tests: ``tests/mem_cache/test_chunk_cache.py`` (``pytest --run-kv``).

Semantics: nothing is ever cached, so

* ``match_prefix`` -> ``MatchResult(0, None)``; ``path_device_indices(None)`` -> empty int64;
* ``insert`` -> ``InsertResult(prefix_len=0)``; ``evict`` -> 0 tokens;
* lock calls are no-ops returning zero deltas; every size is 0;
* ``checkpoint(req, up_to=...)`` leaves the request's KV with the request
  (``req.cache_protected_len`` stays 0, nothing is freed or rewritten).
"""

from __future__ import annotations

from typing import Any

import torch

from zsgl.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
    ReqLike,
)


class ChunkCache(BasePrefixCache):
    def __init__(self, allocator=None, page_size: int = 1) -> None:
        """Attributes: ``allocator``, ``page_size``."""
        self.allocator = allocator
        self.page_size = page_size
        self.device = getattr(allocator, "device", "cpu")

    def reset(self) -> None:
        pass

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        return MatchResult(device_prefix_len=0, last_device_node=None)

    def insert(self, params: InsertParams) -> InsertResult:
        return InsertResult(prefix_len=0)

    def evict(self, params: EvictParams) -> EvictResult:
        return EvictResult(num_tokens_evicted=0)

    def inc_lock_ref(self, node: Any) -> IncLockRefResult:
        return IncLockRefResult(delta=0)

    def dec_lock_ref(self, node: Any) -> DecLockRefResult:
        return DecLockRefResult(delta=0)

    def evictable_size(self) -> int:
        return 0

    def protected_size(self) -> int:
        return 0

    def total_size(self) -> int:
        return 0

    def path_device_indices(self, node: Any) -> torch.Tensor:
        return torch.empty(0, dtype=torch.int64, device=self.device)

    def checkpoint(self, req: ReqLike, *, up_to: int) -> None:
        """No-op: the request keeps owning its KV until it is released."""
