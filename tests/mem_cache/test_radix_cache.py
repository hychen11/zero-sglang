"""S7a red tests for the owner's RadixCache (python/zsgl/mem_cache/radix_cache.py).

Skipped by default. Run them with:

    pytest -q tests/mem_cache --run-radix        # or: ZSGL_RUN_RADIX=1 pytest -q tests/mem_cache

Everything here runs on CPU in milliseconds and needs no model. The spec is the
"Stage 7 / 7a" section of ROADMAP.md plus the docstrings in radix_cache.py.
Agents own this file; if a test is wrong, fix the test, never the owner's code.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from tests.mem_cache.fake_allocator import FakeAllocator
from zsgl.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
    MatchResult,
)
from zsgl.mem_cache.radix_cache import RadixCache, RadixKey

pytestmark = pytest.mark.radix

TICK = 0.002  # seconds between operations whose LRU order matters


# ----------------------------------------------------------------------------- helpers


def make(page_size: int = 1, size: int = 4096) -> tuple[RadixCache, FakeAllocator]:
    alloc = FakeAllocator(size=size, page_size=page_size)
    return RadixCache.create_simulated(mock_allocator=alloc, page_size=page_size), alloc


def match(cache: RadixCache, ids: list[int], extra_key: str | None = None) -> MatchResult:
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(list(ids), extra_key)))


def insert(cache: RadixCache, alloc: FakeAllocator, ids: list[int], extra_key=None):
    """Insert ``ids`` with freshly allocated values; returns (values, InsertResult)."""
    value = alloc.alloc(len(ids))
    res = cache.insert(InsertParams(key=RadixKey(list(ids), extra_key), value=value))
    return value, res


def insert_and_settle(cache: RadixCache, alloc: FakeAllocator, ids: list[int]) -> None:
    """Insert like a well-behaved caller: free duplicates and the unaligned tail, so the
    allocator's live set equals exactly what the tree stores."""
    value, res = insert(cache, alloc, ids)
    stored = len(ids) // cache_page_size(cache) * cache_page_size(cache)
    give_back = torch.cat([value[: res.prefix_len], value[stored:]])
    if len(give_back):
        alloc.free(give_back)


def cache_page_size(cache: RadixCache) -> int:
    return cache.page_size


def nodes(cache: RadixCache) -> list[Any]:
    out, stack = [], list(cache.root_node.children.values())
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(n.children.values())
    return out


def edges(node) -> dict:
    """Tree shape as nested dicts keyed by each node's token tuple."""
    return {tuple(c.key.token_ids): edges(c) for c in node.children.values()}


def tokens(node) -> list[int]:
    return list(node.key.token_ids)


def is_attached(cache: RadixCache, node) -> bool:
    while node is not cache.root_node:
        if node.parent is None or all(c is not node for c in node.parent.children.values()):
            return False
        node = node.parent
    return True


def check_invariants(cache: RadixCache, alloc: FakeAllocator | None = None) -> None:
    page = cache.page_size
    seen: set[int] = set()
    total = evictable = protected = 0
    for n in nodes(cache):
        assert n.value is not None, "nodes left in the tree must hold KV indices"
        assert n.value.dtype == torch.int64
        assert len(n.key) == len(n.value) > 0
        assert len(n.key) % page == 0, "nodes must be page-aligned"
        assert n.parent is not None and n.parent.children[n.key.child_key(page)] is n
        child_locks = sum(c.lock_ref for c in n.children.values())
        assert n.lock_ref >= child_locks, "a parent is locked at least as often as its children"
        vals = [int(v) for v in n.value.tolist()]
        assert seen.isdisjoint(vals), "two nodes share a KV index"
        seen.update(vals)
        total += len(n.value)
        if n.lock_ref > 0:
            protected += len(n.value)
        else:
            evictable += len(n.value)
    assert cache.total_size() == total
    assert cache.evictable_size() == evictable
    assert cache.protected_size() == protected
    assert cache.evictable_size() + cache.protected_size() == cache.total_size()
    if alloc is not None:
        assert seen <= alloc.allocated(), "tree holds an index the allocator considers free"


@dataclass
class FakeReq:
    """Implements zsgl.mem_cache.base_prefix_cache.ReqLike."""

    fill_ids: list[int]
    kv_indices: torch.Tensor
    cache_protected_len: int
    last_node: Any
    lock: Any = None


# ----------------------------------------------------------------------------- RadixKey


def test_radix_key_basics():
    k = RadixKey([1, 2, 3, 4, 5], "a")
    assert len(k) == 5
    assert k[0] == 1
    sub = k[1:3]
    assert isinstance(sub, RadixKey)
    assert list(sub.token_ids) == [2, 3] and sub.extra_key == "a"
    assert list(k.page_aligned(4).token_ids) == [1, 2, 3, 4]
    assert len(k.page_aligned(8)) == 0


def test_child_key():
    k = RadixKey([1, 2, 3, 4, 5])
    assert k.child_key(1) == 1
    assert k.child_key(4) == (1, 2, 3, 4)
    assert RadixKey([1, 2], "a").child_key(1) == ("a", 1)
    assert RadixKey([1, 2], "a").child_key(1) != RadixKey([1, 2], "b").child_key(1)


# ----------------------------------------------------------------------------- matching


def test_empty_tree_and_empty_key():
    cache, _ = make()
    r = match(cache, [1, 2, 3])
    assert r.device_prefix_len == 0 and r.last_device_node is cache.root_node
    r = match(cache, [])
    assert r.device_prefix_len == 0 and r.last_device_node is cache.root_node
    assert len(cache.path_device_indices(cache.root_node)) == 0
    check_invariants(cache)


def test_insert_then_match():
    cache, alloc = make()
    v, res = insert(cache, alloc, [1, 2, 3, 4])
    assert res.prefix_len == 0
    r = match(cache, [1, 2, 3, 4, 5])
    assert r.device_prefix_len == 4
    assert torch.equal(cache.path_device_indices(r.last_device_node), v)
    assert match(cache, [9]).device_prefix_len == 0
    assert match(cache, [1, 2, 3, 4]).device_prefix_len == 4
    check_invariants(cache, alloc)


def test_partial_match_splits_node():
    cache, alloc = make()
    v, _ = insert(cache, alloc, [1, 2, 3, 4])
    leaf = match(cache, [1, 2, 3, 4]).last_device_node
    r = match(cache, [1, 2])
    assert r.device_prefix_len == 2
    assert tokens(r.last_device_node) == [1, 2]
    assert torch.equal(cache.path_device_indices(r.last_device_node), v[:2])
    assert edges(cache.root_node) == {(1, 2): {(3, 4): {}}}
    (child,) = r.last_device_node.children.values()
    assert torch.equal(child.value, v[2:])
    # the existing node object keeps the deeper half, so references held by
    # requests (req.last_node) still point at the full path
    assert child is leaf and tokens(leaf) == [3, 4]
    assert torch.equal(cache.path_device_indices(leaf), v)
    r = match(cache, [1, 2, 3, 4])
    assert r.device_prefix_len == 4
    assert torch.equal(cache.path_device_indices(r.last_device_node), v)
    check_invariants(cache, alloc)


def test_diverging_match_splits_node():
    cache, alloc = make()
    insert(cache, alloc, [1, 2, 3, 4])
    r = match(cache, [1, 2, 9])
    assert r.device_prefix_len == 2
    assert edges(cache.root_node) == {(1, 2): {(3, 4): {}}}
    check_invariants(cache, alloc)


def test_branching_structure_and_prefix_len():
    cache, alloc = make()
    v1, r1 = insert(cache, alloc, [1, 2, 3])
    v2, r2 = insert(cache, alloc, [1, 2, 4])
    v3, r3 = insert(cache, alloc, [1, 5])
    assert (r1.prefix_len, r2.prefix_len, r3.prefix_len) == (0, 2, 1)
    assert edges(cache.root_node) == {(1,): {(2,): {(3,): {}, (4,): {}}, (5,): {}}}
    assert cache.total_size() == 5
    r = match(cache, [1, 2, 4])
    expected = torch.cat([v1[:2], v2[2:]])
    assert torch.equal(cache.path_device_indices(r.last_device_node), expected)
    r = match(cache, [1, 5])
    assert torch.equal(cache.path_device_indices(r.last_device_node), torch.cat([v1[:1], v3[1:]]))
    check_invariants(cache, alloc)


def test_duplicate_insert_keeps_original_values():
    cache, alloc = make()
    v1, _ = insert(cache, alloc, [1, 2, 3, 4])
    _, r2 = insert(cache, alloc, [1, 2, 3, 4])
    assert r2.prefix_len == 4
    assert cache.total_size() == 4
    r = match(cache, [1, 2, 3, 4])
    assert torch.equal(cache.path_device_indices(r.last_device_node), v1)
    check_invariants(cache, alloc)


def test_insert_without_value_stores_token_ids():
    cache, _ = make()
    cache.insert(InsertParams(key=RadixKey([5, 6, 7])))
    r = match(cache, [5, 6, 7])
    assert r.device_prefix_len == 3
    assert cache.path_device_indices(r.last_device_node).tolist() == [5, 6, 7]


def test_extra_key_isolation():
    cache, alloc = make()
    insert(cache, alloc, [1, 2, 3], extra_key="a")
    assert match(cache, [1, 2, 3], extra_key="a").device_prefix_len == 3
    assert match(cache, [1, 2, 3], extra_key="b").device_prefix_len == 0
    assert match(cache, [1, 2, 3]).device_prefix_len == 0
    check_invariants(cache, alloc)


# ----------------------------------------------------------------------------- locks and sizes


def test_size_accounting_with_shared_locks():
    cache, alloc = make()
    insert(cache, alloc, [1, 2, 3, 4])
    insert(cache, alloc, [1, 2, 5, 6])
    assert (cache.total_size(), cache.evictable_size(), cache.protected_size()) == (6, 6, 0)

    a = match(cache, [1, 2, 3, 4]).last_device_node
    b = match(cache, [1, 2, 5, 6]).last_device_node
    assert cache.inc_lock_ref(a).delta == -4  # [3,4] and the shared [1,2]
    assert (cache.evictable_size(), cache.protected_size()) == (2, 4)
    assert cache.inc_lock_ref(b).delta == -2  # only [5,6]; [1,2] is already locked
    assert (cache.evictable_size(), cache.protected_size()) == (0, 6)
    check_invariants(cache, alloc)

    assert cache.dec_lock_ref(a).delta == 2  # [1,2] stays locked by b
    assert (cache.evictable_size(), cache.protected_size()) == (2, 4)
    assert cache.dec_lock_ref(b).delta == 4
    assert (cache.evictable_size(), cache.protected_size()) == (6, 0)
    check_invariants(cache, alloc)


def test_lock_propagates_to_ancestors_not_root():
    cache, alloc = make()
    insert(cache, alloc, [1, 2, 3, 4])
    insert(cache, alloc, [1, 2, 5])
    leaf = match(cache, [1, 2, 3, 4]).last_device_node
    root_lock = cache.root_node.lock_ref
    cache.inc_lock_ref(leaf)
    assert leaf.lock_ref == 1 and leaf.parent.lock_ref == 1
    assert cache.root_node.lock_ref == root_lock
    cache.dec_lock_ref(leaf)
    assert leaf.lock_ref == 0 and leaf.parent.lock_ref == 0
    assert cache.root_node.lock_ref == root_lock


def test_dec_lock_ref_below_zero_asserts():
    cache, alloc = make()
    insert(cache, alloc, [1, 2])
    node = match(cache, [1, 2]).last_device_node
    with pytest.raises(AssertionError):
        cache.dec_lock_ref(node)


def test_lock_on_root_is_noop():
    cache, _ = make()
    assert cache.inc_lock_ref(cache.root_node).delta == 0
    assert cache.dec_lock_ref(cache.root_node).delta == 0


# ----------------------------------------------------------------------------- eviction


def test_lru_eviction_order():
    cache, alloc = make()
    va, _ = insert(cache, alloc, [1, 1])
    time.sleep(TICK)
    vb, _ = insert(cache, alloc, [2, 2])
    time.sleep(TICK)
    vc, _ = insert(cache, alloc, [3, 3])
    time.sleep(TICK)
    match(cache, [1, 1])  # refresh A: B is now the least recently used
    time.sleep(TICK)

    assert cache.evict(EvictParams(num_tokens=1)).num_tokens_evicted == 2
    assert alloc.all_freed() == vb.tolist()
    assert match(cache, [2, 2]).device_prefix_len == 0
    assert match(cache, [1, 1]).device_prefix_len == 2  # also refreshes A again
    time.sleep(TICK)

    assert cache.evict(EvictParams(num_tokens=1)).num_tokens_evicted == 2
    assert sorted(alloc.all_freed()) == sorted(vb.tolist() + vc.tolist())
    assert match(cache, [1, 1]).device_prefix_len == 2
    check_invariants(cache, alloc)


def test_evict_zero_is_noop():
    cache, alloc = make()
    insert(cache, alloc, [1, 2])
    assert cache.evict(EvictParams(num_tokens=0)).num_tokens_evicted == 0
    assert cache.total_size() == 2 and alloc.freed_log == []


def test_eviction_respects_locks():
    cache, alloc = make()
    insert(cache, alloc, [1, 2, 3])
    insert_and_settle(cache, alloc, [1, 2, 4])
    insert(cache, alloc, [5, 6])
    locked = match(cache, [1, 2, 3]).last_device_node
    cache.inc_lock_ref(locked)
    stored_before = {i for n in nodes(cache) for i in n.value.tolist()}
    n_freed = len(alloc.all_freed())

    res = cache.evict(EvictParams(num_tokens=100))
    assert res.num_tokens_evicted == 3  # [4] and [5, 6]; [1, 2] and [3] are locked
    assert cache.total_size() == 3
    assert match(cache, [1, 2, 3]).device_prefix_len == 3
    stored_after = {i for n in nodes(cache) for i in n.value.tolist()}
    assert set(alloc.all_freed()[n_freed:]) == stored_before - stored_after
    check_invariants(cache, alloc)

    assert cache.evict(EvictParams(num_tokens=100)).num_tokens_evicted == 0  # all locked
    cache.dec_lock_ref(locked)
    assert cache.evict(EvictParams(num_tokens=100)).num_tokens_evicted == 3
    assert cache.total_size() == 0


def test_cascading_eviction():
    cache, alloc = make()
    insert(cache, alloc, [1, 2, 3])
    insert_and_settle(cache, alloc, [1, 2, 4])
    stored = {i for n in nodes(cache) for i in n.value.tolist()}
    res = cache.evict(EvictParams(num_tokens=10))
    assert res.num_tokens_evicted == 4  # [3], [4], then their parent [1, 2]
    assert cache.total_size() == 0 and cache.root_node.children == {}
    assert set(alloc.all_freed()) >= stored
    assert match(cache, [1, 2, 3]).device_prefix_len == 0
    check_invariants(cache, alloc)


def test_evict_frees_whole_leaves():
    cache, alloc = make()
    v, _ = insert(cache, alloc, [7, 7, 7, 7, 7])
    assert cache.evict(EvictParams(num_tokens=1)).num_tokens_evicted == 5
    assert sorted(alloc.all_freed()) == sorted(v.tolist())


# ----------------------------------------------------------------------------- page_size > 1


def test_page_aligned_insert_and_match():
    cache, alloc = make(page_size=4)
    v, res = insert(cache, alloc, list(range(10)))
    assert res.prefix_len == 0
    assert cache.total_size() == 8  # the partial last page is not stored
    assert match(cache, [0, 1, 2]).device_prefix_len == 0  # shorter than one page
    r = match(cache, list(range(7)))
    assert r.device_prefix_len == 4
    assert edges(cache.root_node) == {(0, 1, 2, 3): {(4, 5, 6, 7): {}}}
    r = match(cache, list(range(10)))
    assert r.device_prefix_len == 8
    assert torch.equal(cache.path_device_indices(r.last_device_node), v[:8])
    check_invariants(cache, alloc)


def test_page_granular_matching():
    cache, alloc = make(page_size=4)
    insert(cache, alloc, list(range(8)))
    # first page differs in its last token -> no match at all
    assert match(cache, [0, 1, 2, 9, 4, 5, 6, 7]).device_prefix_len == 0
    # second page differs mid-page -> only the first page matches; split at 4, never at 6
    r = match(cache, [0, 1, 2, 3, 4, 5, 99, 99])
    assert r.device_prefix_len == 4
    assert edges(cache.root_node) == {(0, 1, 2, 3): {(4, 5, 6, 7): {}}}
    check_invariants(cache, alloc)


def test_page_aligned_branching_insert():
    cache, alloc = make(page_size=4)
    insert(cache, alloc, list(range(8)))
    _, res = insert(cache, alloc, [0, 1, 2, 3, 9, 9, 9, 9])
    assert res.prefix_len == 4
    assert edges(cache.root_node) == {(0, 1, 2, 3): {(4, 5, 6, 7): {}, (9, 9, 9, 9): {}}}
    assert cache.total_size() == 12
    check_invariants(cache, alloc)


# ----------------------------------------------------------------------------- checkpoint


def test_checkpoint_unfinished_request_twice():
    cache, alloc = make()
    kv = alloc.alloc(8)
    req = FakeReq(list(range(1, 7)), kv.clone(), 0, cache.root_node)

    cache.checkpoint(req, up_to=6)  # e.g. end of the first prefill chunk
    assert req.cache_protected_len == 6
    assert req.last_node.lock_ref == 1
    assert torch.equal(cache.path_device_indices(req.last_node), kv[:6])
    assert (cache.protected_size(), cache.evictable_size()) == (6, 0)
    assert alloc.freed_log == []

    req.fill_ids += [7, 8]
    cache.checkpoint(req, up_to=8)
    assert req.cache_protected_len == 8
    assert torch.equal(req.kv_indices, kv)
    assert torch.equal(cache.path_device_indices(req.last_node), kv)
    assert (cache.protected_size(), cache.evictable_size()) == (8, 0)
    assert alloc.freed_log == []
    check_invariants(cache, alloc)

    cache.dec_lock_ref(req.last_node)  # what release_kv_cache does at the end
    assert (cache.protected_size(), cache.evictable_size()) == (0, 8)


def test_checkpoint_after_admission_match():
    """Normal path: the request matched a cached prefix when it was admitted."""
    cache, alloc = make()
    va, _ = insert(cache, alloc, [1, 2, 3, 4])
    r = match(cache, [1, 2, 3, 4, 5, 6])
    cache.inc_lock_ref(r.last_device_node)
    kv = torch.cat([cache.path_device_indices(r.last_device_node), alloc.alloc(2)])
    req = FakeReq([1, 2, 3, 4, 5, 6], kv.clone(), r.device_prefix_len, r.last_device_node)

    cache.checkpoint(req, up_to=6)
    assert alloc.freed_log == []  # nothing duplicated
    assert req.cache_protected_len == 6
    assert torch.equal(req.kv_indices, kv)
    assert tokens(req.last_node) == [5, 6]
    assert r.last_device_node.lock_ref == 1  # still locked, now as an ancestor
    assert (cache.protected_size(), cache.total_size()) == (6, 6)
    check_invariants(cache, alloc)


def test_checkpoint_frees_duplicates_of_shared_prefix():
    """B computed [1,2,3,4] itself (e.g. raced with A); the tree's copy wins."""
    cache, alloc = make()
    va, _ = insert(cache, alloc, [1, 2, 3, 4])
    kvb = alloc.alloc(6)
    req = FakeReq([1, 2, 3, 4, 5, 6], kvb.clone(), 0, cache.root_node)

    cache.checkpoint(req, up_to=6)
    assert alloc.all_freed() == kvb[:4].tolist()
    assert torch.equal(req.kv_indices[:4], va)
    assert torch.equal(req.kv_indices[4:], kvb[4:])
    assert req.cache_protected_len == 6
    assert torch.equal(cache.path_device_indices(req.last_node), torch.cat([va, kvb[4:]]))
    assert (cache.protected_size(), cache.evictable_size()) == (6, 0)
    check_invariants(cache, alloc)


def test_checkpoint_leaves_partial_page_with_request():
    cache, alloc = make(page_size=4)
    kv = alloc.alloc(6)
    req = FakeReq([1, 2, 3, 4, 5, 6], kv.clone(), 0, cache.root_node)
    cache.checkpoint(req, up_to=6)
    assert req.cache_protected_len == 4
    assert cache.total_size() == 4
    assert torch.equal(req.kv_indices, kv)  # tail [4:6] untouched, still the request's
    assert alloc.freed_log == []
    assert torch.equal(cache.path_device_indices(req.last_node), kv[:4])
    check_invariants(cache, alloc)


# ----------------------------------------------------------------------------- reset / disable / debug


def test_reset():
    cache, alloc = make()
    insert(cache, alloc, [1, 2, 3])
    cache.reset()
    assert cache.total_size() == 0 and cache.evictable_size() == 0
    assert match(cache, [1, 2, 3]).device_prefix_len == 0


def test_disabled_cache():
    alloc = FakeAllocator(64)
    cache = RadixCache(allocator=alloc, page_size=1, disable=True)
    v = alloc.alloc(3)
    assert cache.insert(InsertParams(key=RadixKey([1, 2, 3]), value=v)).prefix_len == 0
    r = match(cache, [1, 2, 3])
    assert r.device_prefix_len == 0 and r.last_device_node is cache.root_node
    assert cache.total_size() == 0
    assert cache.evict(EvictParams(num_tokens=10)).num_tokens_evicted == 0


def test_checkpoint_on_disabled_cache_is_noop():
    """Nothing is stored, so every slot must stay the request's (it frees them itself)."""
    alloc = FakeAllocator(64)
    cache = RadixCache(allocator=alloc, page_size=1, disable=True)
    kv = alloc.alloc(3)
    req = FakeReq([1, 2, 3], kv.clone(), 0, cache.root_node)
    cache.checkpoint(req, up_to=3)
    assert req.cache_protected_len == 0
    assert torch.equal(req.kv_indices, kv)
    assert req.last_node is cache.root_node
    assert alloc.freed_log == []


def test_pretty_print_runs(capsys):
    cache, alloc = make()
    insert(cache, alloc, [1, 2, 3])
    insert(cache, alloc, [1, 2, 4])
    cache.pretty_print()
    assert capsys.readouterr().out


# ----------------------------------------------------------------------------- fuzz


def _ref_match(inserted: list[list[int]], key: list[int], page: int) -> int:
    best = 0
    for k in inserted:
        n = 0
        while n < min(len(k), len(key)) and k[n] == key[n]:
            n += 1
        best = max(best, n)
    return best // page * page


@pytest.mark.parametrize("page_size", [1, 4])
def test_fuzz_match_against_reference(page_size):
    rng = random.Random(1234 + page_size)
    cache, alloc = make(page_size=page_size, size=1 << 16)
    inserted: list[list[int]] = []
    for _ in range(400):
        key = [rng.randrange(3) for _ in range(rng.randrange(0, 13))]
        if rng.random() < 0.5:
            insert_and_settle(cache, alloc, key)
            aligned = key[: len(key) // page_size * page_size]
            if aligned:
                inserted.append(aligned)
        else:
            r = match(cache, key)
            assert r.device_prefix_len == _ref_match(inserted, key, page_size), key
            assert len(cache.path_device_indices(r.last_device_node)) == r.device_prefix_len
        check_invariants(cache, alloc)
    assert alloc.allocated() == {i for n in nodes(cache) for i in n.value.tolist()}


@pytest.mark.parametrize("page_size", [1, 4])
def test_fuzz_lock_evict_invariants(page_size):
    rng = random.Random(99 + page_size)
    cache, alloc = make(page_size=page_size, size=1 << 16)
    locked: list[Any] = []
    for _ in range(1000):
        op = rng.random()
        if op < 0.4:
            insert_and_settle(cache, alloc, [rng.randrange(4) for _ in range(rng.randrange(1, 17))])
        elif op < 0.6:
            r = match(cache, [rng.randrange(4) for _ in range(rng.randrange(1, 17))])
            if r.last_device_node is not cache.root_node:
                cache.inc_lock_ref(r.last_device_node)
                locked.append(r.last_device_node)
        elif op < 0.8 and locked:
            cache.dec_lock_ref(locked.pop(rng.randrange(len(locked))))
        else:
            want = rng.randrange(0, 12)
            evictable, total = cache.evictable_size(), cache.total_size()
            got = cache.evict(EvictParams(num_tokens=want)).num_tokens_evicted
            assert got >= min(want, evictable)
            assert cache.total_size() == total - got
        check_invariants(cache, alloc)
        assert alloc.allocated() == {i for n in nodes(cache) for i in n.value.tolist()}
        for node in locked:
            assert is_attached(cache, node), "a locked node was evicted"

    for node in locked:
        cache.dec_lock_ref(node)
    cache.evict(EvictParams(num_tokens=1 << 30))
    assert cache.total_size() == 0
    assert alloc.allocated() == set()
