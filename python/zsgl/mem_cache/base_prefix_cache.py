"""Prefix-cache interface shared by RadixCache (S7a, owner) and ChunkCache (S5).

Mirrors upstream ``sglang/srt/mem_cache/base_prefix_cache.py`` minus the mamba / SWA /
HiCache / KV-event / EAGLE branches. S4/S5 code is written against ``BasePrefixCache``
from day one; S7b only swaps the implementation.

Interface-drift rule (ROADMAP "哪里偏紧"): this file, ``AllocatorLike`` and ``ReqLike``
change only in a dedicated PR that also updates ``tests/mem_cache/test_radix_cache.py``
and the owner's ``radix_cache.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from zsgl.mem_cache.radix_cache import RadixKey


# ---------------------------------------------------------------- params / results


@dataclass
class MatchPrefixParams:
    key: RadixKey


@dataclass
class InsertParams:
    key: RadixKey
    # KV indices (int64), one per token of ``key``. ``None`` -> the tree stores the
    # token ids themselves (test-only fallback, same as upstream).
    value: torch.Tensor | None = None
    priority: int = 0


@dataclass
class EvictParams:
    num_tokens: int = 0


@dataclass
class InsertResult:
    # Length (page-aligned) of ``key`` that was ALREADY in the tree. The caller owns
    # ``value[:prefix_len]`` duplicates and must return them to the allocator.
    prefix_len: int
    last_device_node: Any = None


@dataclass
class EvictResult:
    num_tokens_evicted: int = 0


@dataclass
class IncLockRefResult:
    delta: int = 0  # change of evictable_size() (<= 0)


@dataclass
class DecLockRefResult:
    delta: int = 0  # change of evictable_size() (>= 0)


class MatchResult(NamedTuple):
    device_prefix_len: int
    last_device_node: Any
    # upstream also has last_host_node / best_match_node / host_hit_length (HiCache);
    # added in S7c-3.


# ---------------------------------------------------------------- collaborators


@runtime_checkable
class AllocatorLike(Protocol):
    """What the prefix cache needs from the KV slot allocator.

    S5's ``TokenToKVPoolAllocator`` / ``PagedTokenToKVPoolAllocator`` must satisfy it;
    tests use ``tests/mem_cache/fake_allocator.py::FakeAllocator``.
    """

    page_size: int

    def free(self, free_index: torch.Tensor) -> None: ...


@runtime_checkable
class ReqLike(Protocol):
    """Request fields the prefix cache reads/writes (names from upstream ``Req`` / ``req.kv``).

    S4's ``zsgl.managers.schedule_batch.Req`` must provide these.
    """

    fill_ids: list[int]  # prompt + generated tokens so far
    kv_indices: torch.Tensor  # this req's row of req_to_token (int64), len >= len(fill_ids)
    cache_protected_len: int  # prefix owned by the tree; the req must not free it
    last_node: Any  # deepest tree node this req holds a lock on
    lock: Any  # implementation-defined lock handle (may be unused)


# ---------------------------------------------------------------- interface


class BasePrefixCache(ABC):
    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def match_prefix(self, params: MatchPrefixParams) -> MatchResult: ...

    @abstractmethod
    def insert(self, params: InsertParams) -> InsertResult: ...

    @abstractmethod
    def evict(self, params: EvictParams) -> EvictResult: ...

    @abstractmethod
    def inc_lock_ref(self, node: Any) -> IncLockRefResult: ...

    @abstractmethod
    def dec_lock_ref(self, node: Any) -> DecLockRefResult: ...

    @abstractmethod
    def evictable_size(self) -> int: ...

    @abstractmethod
    def protected_size(self) -> int: ...

    @abstractmethod
    def total_size(self) -> int: ...

    @abstractmethod
    def path_device_indices(self, node: Any) -> torch.Tensor:
        """Concatenated KV indices on the root -> ``node`` path."""

    @abstractmethod
    def checkpoint(self, req: ReqLike, *, up_to: int) -> None:
        """Cache ``req.fill_ids[:up_to]`` (old name: ``cache_unfinished_req``)."""
