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

_TODO = "Stage 5: written by the owner (see ROADMAP.md)"


class ChunkCache(BasePrefixCache):
    def __init__(self, allocator=None, page_size: int = 1) -> None:
        """Attributes: ``allocator``, ``page_size``."""
        raise NotImplementedError(_TODO)

    def reset(self) -> None:
        raise NotImplementedError(_TODO)

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        raise NotImplementedError(_TODO)

    def insert(self, params: InsertParams) -> InsertResult:
        raise NotImplementedError(_TODO)

    def evict(self, params: EvictParams) -> EvictResult:
        raise NotImplementedError(_TODO)

    def inc_lock_ref(self, node: Any) -> IncLockRefResult:
        raise NotImplementedError(_TODO)

    def dec_lock_ref(self, node: Any) -> DecLockRefResult:
        raise NotImplementedError(_TODO)

    def evictable_size(self) -> int:
        raise NotImplementedError(_TODO)

    def protected_size(self) -> int:
        raise NotImplementedError(_TODO)

    def total_size(self) -> int:
        raise NotImplementedError(_TODO)

    def path_device_indices(self, node: Any) -> torch.Tensor:
        raise NotImplementedError(_TODO)

    def checkpoint(self, req: ReqLike, *, up_to: int) -> None:
        raise NotImplementedError(_TODO)
