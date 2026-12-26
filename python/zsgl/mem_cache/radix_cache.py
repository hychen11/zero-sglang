"""Radix-tree prefix cache (S7a) -- 👤 OWNER-WRITTEN. Agents must not implement this file.

This is the skeleton delivered in S0: signatures and contracts only, every body raises
``NotImplementedError``. The spec is ROADMAP.md "Stage 7 / 7a 接口规格"; the red tests in
``tests/mem_cache/test_radix_cache.py`` pin the behaviour. Run them with::

    pytest -q tests/mem_cache --run-radix        # or ZSGL_RUN_RADIX=1 pytest ...

If a test exposes a bug, agents add a failing test and leave the fix to the owner.

Upstream counterpart: ``sglang/srt/mem_cache/radix_cache.py`` (``RadixKey``, ``TreeNode``,
``RadixCache``), minus mamba / SWA / HiCache / KV events / bigram (EAGLE) / metrics.

Contract details the tests rely on:

* KV indices are 1-D ``torch.int64`` tensors (CPU in the tests).
* Public attributes: ``RadixKey.token_ids`` (list of ints), ``RadixKey.extra_key``,
  ``RadixCache.page_size``, ``RadixCache.root_node``.
* Splitting a node keeps the existing ``TreeNode`` object as the *deeper* half and
  inserts a new parent for the shared prefix (as upstream ``_split_node`` does), so a
  node a request holds (``req.last_node``) keeps denoting the same full path.
* ``RadixCache.root_node`` is a ``TreeNode`` with an empty key. Its ``children`` are keyed
  by ``RadixKey.child_key(page_size)``. ``inc_lock_ref`` / ``dec_lock_ref`` walk up to,
  but never modify, the root.
* ``TreeNode.key`` is the node's own ``RadixKey`` segment (``key.token_ids`` is a list of
  ints); ``TreeNode.value`` is an int64 tensor of the same length.
* With ``page_size > 1`` keys are truncated to a page multiple (``page_aligned``) before
  matching or inserting, and nodes are only ever split at page boundaries.
* Timestamps come from ``time.monotonic()``.
* ``evict`` returns each evicted node's ``value`` to ``allocator.free``.
* ``dec_lock_ref`` on a node whose ``lock_ref`` is already 0 raises ``AssertionError``.
* ``evictable_size() + protected_size() == total_size()`` at all times.
"""

from __future__ import annotations

import time  # noqa: F401  (use time.monotonic() for access / creation times)
from typing import Any

import torch

from zsgl.mem_cache.base_prefix_cache import (
    AllocatorLike,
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

_TODO = "Stage 7a: written by the owner (see ROADMAP.md)"


class RadixKey:
    """A token-id sequence plus an optional namespace tag (``extra_key``, e.g. a LoRA id).

    Keys with different ``extra_key`` never share tree nodes.
    """

    def __init__(self, token_ids: list[int], extra_key: str | None = None) -> None:
        self.token_ids = token_ids
        self.extra_key = extra_key

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, idx: int | slice) -> Any:
        """``key[i]`` -> token id; ``key[a:b]`` -> ``RadixKey`` with the same ``extra_key``."""
        raise NotImplementedError(_TODO)

    def page_aligned(self, page_size: int) -> RadixKey:
        """Truncate to the largest multiple of ``page_size``."""
        raise NotImplementedError(_TODO)

    def child_key(self, page_size: int = 1) -> Any:
        """Hashable key for ``TreeNode.children``.

        Without ``extra_key``: the first token id when ``page_size == 1``, else the tuple
        of the first ``page_size`` token ids. With ``extra_key``: ``(extra_key, <that>)``.
        """
        raise NotImplementedError(_TODO)


class TreeNode:
    """One edge-compressed node.

    Fields: ``children`` (dict child_key -> TreeNode), ``parent``, ``key`` (RadixKey),
    ``value`` (int64 KV indices, same length as ``key``), ``lock_ref``,
    ``last_access_time``, ``creation_time``, ``hit_count``, ``priority``, ``id`` (unique).
    """

    counter = 0

    def __init__(self, id: int | None = None, priority: int = 0) -> None:
        raise NotImplementedError(_TODO)

    @property
    def evicted(self) -> bool:
        """``value is None``."""
        raise NotImplementedError(_TODO)

    def __lt__(self, other: TreeNode) -> bool:
        """Order by ``last_access_time`` (LRU heap)."""
        raise NotImplementedError(_TODO)


class RadixCache(BasePrefixCache):
    def __init__(
        self,
        allocator: AllocatorLike | None = None,
        page_size: int = 1,
        eviction_policy: str = "lru",
        disable: bool = False,
    ) -> None:
        raise NotImplementedError(_TODO)

    @classmethod
    def create_simulated(
        cls, mock_allocator: AllocatorLike | None = None, page_size: int = 1
    ) -> RadixCache:
        """Construct without memory pools (tests / simulation), same name as upstream."""
        raise NotImplementedError(_TODO)

    # ------------------------------------------------------------ public API

    def reset(self) -> None:
        """Back to an empty tree (frees nothing to the allocator)."""
        raise NotImplementedError(_TODO)

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        """Longest cached prefix of ``params.key`` (after page alignment).

        Splits a node when the match ends inside it, so ``last_device_node`` covers exactly
        the matched prefix. Refreshes ``last_access_time`` along the path. An empty key or
        ``disable=True`` gives ``MatchResult(0, root_node)``.
        """
        raise NotImplementedError(_TODO)

    def insert(self, params: InsertParams) -> InsertResult:
        """Insert ``key`` (page-aligned) with ``value`` truncated to the same length.

        Returns the length that was already present. New nodes start unlocked (evictable).
        ``value=None`` stores the token ids as values. ``disable=True`` stores nothing and
        returns ``InsertResult(prefix_len=0)``.
        """
        raise NotImplementedError(_TODO)

    def evict(self, params: EvictParams) -> EvictResult:
        """Evict whole unlocked leaves, oldest ``last_access_time`` first (LRU), until at
        least ``num_tokens`` are freed or nothing evictable is left.

        A parent that becomes an unlocked leaf is a candidate within the same call.
        """
        raise NotImplementedError(_TODO)

    def inc_lock_ref(self, node: TreeNode) -> IncLockRefResult:
        """Increment ``lock_ref`` on ``node`` and every ancestor below the root."""
        raise NotImplementedError(_TODO)

    def dec_lock_ref(self, node: TreeNode) -> DecLockRefResult:
        """Inverse of ``inc_lock_ref``."""
        raise NotImplementedError(_TODO)

    def evictable_size(self) -> int:
        raise NotImplementedError(_TODO)

    def protected_size(self) -> int:
        raise NotImplementedError(_TODO)

    def total_size(self) -> int:
        raise NotImplementedError(_TODO)

    def path_device_indices(self, node: TreeNode) -> torch.Tensor:
        """Concatenated values from the root down to ``node`` (empty int64 for the root)."""
        raise NotImplementedError(_TODO)

    def checkpoint(self, req: ReqLike, *, up_to: int) -> None:
        """Insert ``req.fill_ids[:up_to]`` into the tree (old name: cache_unfinished_req).

        With ``L = up_to`` rounded down to a page multiple and ``p`` the insert's
        ``prefix_len``:

        1. insert ``fill_ids[:L]`` with ``req.kv_indices[:L]``;
        2. free ``req.kv_indices[req.cache_protected_len:p]`` (the request's duplicates of
           KV the tree already had);
        3. match again and write the tree's indices into
           ``req.kv_indices[req.cache_protected_len:L]``;
        4. ``req.cache_protected_len = L``;
        5. ``dec_lock_ref(req.last_node)``, ``inc_lock_ref(new_node)``,
           ``req.last_node = new_node``.

        ``req.kv_indices[L:up_to]`` stays owned by the request.
        """
        raise NotImplementedError(_TODO)

    def pretty_print(self) -> None:
        raise NotImplementedError(_TODO)
