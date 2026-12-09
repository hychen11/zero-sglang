"""S5 red tests: ChunkCache (owner: python/zsgl/mem_cache/chunk_cache.py).

Run: ``pytest -q tests/mem_cache/test_chunk_cache.py --run-kv``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch

from tests.mem_cache.fake_allocator import FakeAllocator
from zsgl.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from zsgl.mem_cache.chunk_cache import ChunkCache

pytestmark = pytest.mark.kv


class _Key:
    """Stand-in for RadixKey: ChunkCache must not need the radix tree."""

    def __init__(self, ids):
        self.token_ids = list(ids)

    def __len__(self):
        return len(self.token_ids)


@dataclass
class _Req:
    fill_ids: list[int]
    kv_indices: torch.Tensor
    cache_protected_len: int = 0
    last_node: Any = None
    lock: Any = None


def test_chunk_cache_shares_nothing():
    alloc = FakeAllocator(16)
    cache = ChunkCache(alloc, page_size=1)
    assert isinstance(cache, BasePrefixCache)
    m = cache.match_prefix(MatchPrefixParams(key=_Key([1, 2, 3])))
    assert m.device_prefix_len == 0
    assert cache.path_device_indices(m.last_device_node).numel() == 0
    assert cache.path_device_indices(m.last_device_node).dtype == torch.int64
    r = cache.insert(InsertParams(key=_Key([1, 2, 3]), value=alloc.alloc(3)))
    assert r.prefix_len == 0
    assert cache.evict(EvictParams(num_tokens=10)).num_tokens_evicted == 0
    assert cache.inc_lock_ref(m.last_device_node).delta == 0
    assert cache.dec_lock_ref(m.last_device_node).delta == 0
    assert cache.evictable_size() == cache.protected_size() == cache.total_size() == 0
    cache.reset()


def test_chunk_cache_checkpoint_leaves_kv_with_request():
    alloc = FakeAllocator(16)
    cache = ChunkCache(alloc, page_size=1)
    kv = alloc.alloc(5)
    req = _Req([10, 11, 12, 13, 14], kv.clone())
    cache.checkpoint(req, up_to=5)
    assert torch.equal(req.kv_indices, kv)
    assert req.cache_protected_len == 0
    assert alloc.num_free() == 11, "nothing freed"
