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

import heapq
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
        if isinstance(idx, slice):
            return RadixKey(self.token_ids[idx], self.extra_key)
        return self.token_ids[idx]

    def page_aligned(self, page_size: int) -> RadixKey:
        """Truncate to the largest multiple of ``page_size``."""
        size = len(self.token_ids) // page_size * page_size
        return self[:size]

    def child_key(self, page_size: int = 1) -> Any:
        """return Hashable key for ``TreeNode.children``.

        Without ``extra_key``: the first token id when ``page_size == 1``, else the tuple
        of the first ``page_size`` token ids. With ``extra_key``: ``(extra_key, <that>)``.
        """
        if page_size == 1:
            tok = self.token_ids[0]
        else:
            tok = tuple(self.token_ids[:page_size])
        if self.extra_key is None:
            return tok
        else:
            return self.extra_key, tok


class TreeNode:
    """One edge-compressed node.

    Fields: ``children`` (dict child_key -> TreeNode), ``parent``, ``key`` (RadixKey),
    ``value`` (int64 KV indices, same length as ``key``), ``lock_ref``,
    ``last_access_time``, ``creation_time``, ``hit_count``, ``priority``, ``id`` (unique).
    """

    counter = 0

    def __init__(self, id: int | None = None, priority: int = 0) -> None:
        self.id = TreeNode.counter if id is None else id
        TreeNode.counter += 1

        self.children = {}
        self.parent = None

        self.key = None
        self.value = None
        self.lock_ref = 0
        self.last_access_time = time.monotonic()
        self.creation_time = time.monotonic()
        self.hit_count = 0
        self.priority = priority

    @property
    def evicted(self) -> bool:
        """``value is None``."""
        if self.value is None:
            return True
        return False

    def __lt__(self, other: TreeNode) -> bool:
        """Order by ``last_access_time`` (LRU heap)."""
        return self.last_access_time < other.last_access_time


def _match_len(a: RadixKey, b: RadixKey, page_size) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i // page_size * page_size


class RadixCache(BasePrefixCache):
    def __init__(
        self,
        allocator: AllocatorLike | None = None,
        page_size: int = 1,
        eviction_policy: str = "lru",
        disable: bool = False,
    ) -> None:
        self.allocator = allocator
        self.page_size = page_size
        self.eviction_policy = eviction_policy
        self.disable = disable
        self.reset()

    @classmethod
    def create_simulated(
        cls, mock_allocator: AllocatorLike | None = None, page_size: int = 1
    ) -> RadixCache:
        """Construct without memory pools (tests / simulation), same name as upstream."""
        return cls(allocator=mock_allocator, page_size=page_size)

    # ------------------------------------------------------------ public API

    def reset(self) -> None:
        """Back to an empty tree (frees nothing to the allocator)."""
        self.root_node = TreeNode()
        self.root_node.key = RadixKey([])
        self.root_node.value = torch.empty(0, dtype=torch.int64)
        self._evictable_size = 0
        self._protected_size = 0

    def _split_node(self, node: TreeNode, size: int) -> TreeNode:
        parent = node.parent

        # get new node
        newKey = RadixKey(node.key.token_ids[:size], node.key.extra_key)
        newValue = node.value[:size].clone()
        # update old node
        node.key.token_ids = node.key.token_ids[size:]
        node.value = node.value[size:].clone()

        newNode = TreeNode(priority=node.priority)
        newNode.key = newKey
        newNode.value = newValue
        newNode.lock_ref = node.lock_ref
        newNode.last_access_time = node.last_access_time

        parent.children[newKey.child_key(self.page_size)] = newNode
        newNode.parent = parent
        newNode.children[node.key.child_key(self.page_size)] = node
        node.parent = newNode

        return newNode

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        """Longest cached prefix of ``params.key`` (after page alignment).

        Splits a node when the match ends inside it, so ``last_device_node`` covers exactly
        the matched prefix. Refreshes ``last_access_time`` along the path. An empty key or
        ``disable=True`` gives ``MatchResult(0, root_node)``.
        """
        key = params.key.page_aligned(self.page_size)
        if self.disable or len(key) == 0:
            return MatchResult(0, self.root_node)

        cur = self.root_node
        matched = 0
        while len(key) > 0:
            child = cur.children.get(key.child_key(self.page_size))
            if child is None:
                break
            n = _match_len(key, child.key, self.page_size)
            if n < len(child.key):
                child = self._split_node(child, n)
            child.last_access_time = time.monotonic()
            cur = child
            matched += n
            key = key[n:]
        return MatchResult(matched, cur)

    def insert(self, params: InsertParams) -> InsertResult:
        """Insert ``key`` (page-aligned) with ``value`` truncated to the same length.

        Returns the length that was already present. New nodes start unlocked (evictable).
        ``value=None`` stores the token ids as values. ``disable=True`` stores nothing and
        returns ``InsertResult(prefix_len=0)``.
        """
        key = params.key.page_aligned(self.page_size)
        value = params.value
        if value is None:
            value = torch.tensor(key.token_ids, dtype=torch.int64)
        value = value[: len(key)]
        if self.disable or len(key) == 0:
            return InsertResult(0)

        cur = self.root_node
        matched = 0
        while len(key) > 0:
            child = cur.children.get(key.child_key(self.page_size))
            if child is None:
                break
            n = _match_len(key, child.key, self.page_size)
            if n < len(child.key):
                child = self._split_node(child, n)
            child.last_access_time = time.monotonic()
            cur = child
            matched += n
            key = key[n:]
            value = value[n:]
        if len(key) > 0:
            newNode = TreeNode(priority=params.priority)
            newNode.key = key
            newNode.value = value.clone()
            newNode.parent = cur
            cur.children[key.child_key(self.page_size)] = newNode
            self._evictable_size += len(key)
            cur = newNode
        return InsertResult(matched, cur)

    def getleaf(self, node: TreeNode) -> list[TreeNode]:
        leaves = []
        for child in node.children.values():
            if child.children:
                leaves.extend(self.getleaf(child))
            elif child.lock_ref == 0:
                leaves.append(child)
        return leaves

    def evict(self, params: EvictParams) -> EvictResult:
        """Evict whole unlocked leaves, oldest ``last_access_time`` first (LRU), until at
        least ``num_tokens`` are freed or nothing evictable is left.

        A parent that becomes an unlocked leaf is a candidate within the same call.
        """
        leaves = self.getleaf(self.root_node)
        heapq.heapify(leaves)
        evicted = 0
        while evicted < params.num_tokens and leaves:
            cur = heapq.heappop(leaves)
            parent = cur.parent
            n = len(cur.key)

            self.allocator.free(cur.value)  # return slots
            del parent.children[cur.key.child_key(self.page_size)]
            self._evictable_size -= n
            evicted += n

            if parent is not self.root_node and not parent.children and parent.lock_ref == 0:
                heapq.heappush(leaves, parent)
        return EvictResult(evicted)

    def inc_lock_ref(self, node: TreeNode) -> IncLockRefResult:
        """Increment ``lock_ref`` on ``node`` and every ancestor below the root."""
        cur = node
        res = IncLockRefResult()
        while cur.parent is not None:
            if cur.lock_ref == 0:
                n = len(cur.key)
                self._evictable_size -= n
                self._protected_size += n
                res.delta -= n
            cur.lock_ref += 1
            cur = cur.parent
        return res

    def dec_lock_ref(self, node: TreeNode) -> DecLockRefResult:
        """Inverse of ``inc_lock_ref``."""
        cur = node
        res = DecLockRefResult()
        while cur.parent is not None:
            assert cur.lock_ref > 0, "dec_lock_ref on an unlocked node"
            if cur.lock_ref == 1:
                n = len(cur.key)
                self._evictable_size += n
                self._protected_size -= n
                res.delta += n
            cur.lock_ref -= 1
            cur = cur.parent
        return res

    def evictable_size(self) -> int:
        return self._evictable_size

    def protected_size(self) -> int:
        return self._protected_size

    def total_size(self) -> int:
        return self._protected_size + self._evictable_size

    def path_device_indices(self, node: TreeNode) -> torch.Tensor:
        """Concatenated values from the root down to ``node`` (empty int64 for the root)."""
        res = []
        cur = node
        while cur.parent is not None:
            res.append(cur.value)
            cur = cur.parent
        if not res:
            return self.root_node.value
        res.reverse()
        return torch.cat(res)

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
        if self.disable:
            return

        L = up_to // self.page_size * self.page_size
        key = RadixKey(req.fill_ids[:L])

        insert_res = self.insert(InsertParams(key, req.kv_indices[:L]))
        prefix_len = insert_res.prefix_len

        start = req.cache_protected_len
        if prefix_len > start:
            self.allocator.free(req.kv_indices[start:prefix_len])
        match_res = self.match_prefix(MatchPrefixParams(key))
        new_node = match_res.last_device_node
        req.kv_indices[start:L] = self.path_device_indices(new_node)[start:L]
        req.cache_protected_len = L
        self.dec_lock_ref(req.last_node)
        self.inc_lock_ref(new_node)
        req.last_node = new_node

    def pretty_print(self) -> None:
        self._print_node(self.root_node, 0)
        print(
            f"total={self.total_size()} evictable={self._evictable_size} protected={self._protected_size}"
        )

    def _print_node(self, node: TreeNode, depth: int) -> None:
        for child in node.children.values():
            print(
                "  " * depth
                + f"{child.key.token_ids} value={child.value.tolist()} lock={child.lock_ref}"
            )
            self._print_node(child, depth + 1)
