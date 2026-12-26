"""S7b red tests: ``release_kv_cache`` and ``evict_from_tree_cache`` (owner: mem_cache/common.py).

Run: ``pytest -q tests/mem_cache/test_common.py --run-glue --run-kv`` (radix cases also
``--run-radix``), or ``--run-owner``.

The other helpers in ``common.py`` (``alloc_for_extend`` ...) are suggested seams only; they
are exercised through the scheduler tests in ``tests/managers``.
"""

from __future__ import annotations

import pytest
import torch

from zsgl.managers.schedule_batch import Req
from zsgl.mem_cache.base_prefix_cache import InsertParams
from zsgl.sampling.sampling_params import SamplingParams

pytestmark = [pytest.mark.glue, pytest.mark.kv]


def _setup(page_size: int, radix: bool, size: int = 64):
    from zsgl.mem_cache.allocator import PagedTokenToKVPoolAllocator, TokenToKVPoolAllocator
    from zsgl.mem_cache.memory_pool import ReqToTokenPool

    r2t = ReqToTokenPool(4, 128)
    alloc = (
        TokenToKVPoolAllocator(size)
        if page_size == 1
        else PagedTokenToKVPoolAllocator(size, page_size)
    )
    if radix:
        from zsgl.mem_cache.radix_cache import RadixCache

        tree = RadixCache(alloc, page_size)
    else:
        from zsgl.mem_cache.chunk_cache import ChunkCache

        tree = ChunkCache(alloc, page_size)
    return r2t, alloc, tree


def _finished_req(r2t, alloc, tree, prompt, output, page_size):
    """A request that ran to completion: KV for every token except the last output."""
    req = Req("r", prompt, SamplingParams(max_new_tokens=len(output)))
    req.output_ids = list(output)
    req.fill_ids = prompt + output
    n_kv = len(req.fill_ids) - 1
    (row,) = r2t.alloc(1)
    need = -(-n_kv // page_size) * page_size
    slots = alloc.alloc(need)[:n_kv]
    r2t.write((row, slice(0, n_kv)), slots)
    req.req_pool_idx = row
    req.kv_indices = r2t.req_to_token[row]
    req.kv_allocated_len = n_kv
    req.last_node = getattr(tree, "root_node", None)
    return req, slots


def _release(req, tree, alloc, r2t, checkpoint):
    from zsgl.mem_cache.common import release_kv_cache

    release_kv_cache(req, tree, alloc, r2t, checkpoint=checkpoint)


@pytest.mark.parametrize("page_size", [1, 4])
def test_release_with_chunk_cache_frees_everything(page_size):
    r2t, alloc, tree = _setup(page_size, radix=False)
    req, _ = _finished_req(r2t, alloc, tree, list(range(1, 8)), [50, 51, 52], page_size)
    _release(req, tree, alloc, r2t, checkpoint=True)
    assert alloc.available_size() == 64
    assert r2t.available_size() == 4
    assert req.req_pool_idx is None


@pytest.mark.parametrize("checkpoint", [True, False])
def test_release_of_queued_request_is_a_noop(checkpoint):
    """Aborted while still waiting: no slots, no row, no lock, so nothing to return."""
    r2t, alloc, tree = _setup(1, radix=False)
    req = Req("queued", [1, 2, 3], SamplingParams(max_new_tokens=4))
    _release(req, tree, alloc, r2t, checkpoint=checkpoint)
    assert alloc.available_size() == 64
    assert r2t.available_size() == 4
    assert req.req_pool_idx is None and req.kv_indices is None


@pytest.mark.radix
def test_release_with_radix_keeps_kv_in_tree():
    r2t, alloc, tree = _setup(1, radix=True)
    prompt, out = list(range(1, 8)), [50, 51, 52]
    req, slots = _finished_req(r2t, alloc, tree, prompt, out, 1)
    _release(req, tree, alloc, r2t, checkpoint=True)
    assert tree.total_size() == 9, "prompt + all outputs but the last have KV"
    assert tree.protected_size() == 0, "the request's lock was dropped"
    assert alloc.available_size() == 64 - 9
    assert r2t.available_size() == 4
    from zsgl.mem_cache.base_prefix_cache import MatchPrefixParams
    from zsgl.mem_cache.radix_cache import RadixKey

    m = tree.match_prefix(MatchPrefixParams(key=RadixKey(prompt + out)))
    assert m.device_prefix_len == 9
    assert torch.equal(tree.path_device_indices(m.last_device_node), slots)


@pytest.mark.radix
def test_release_with_radix_paged_frees_partial_page():
    r2t, alloc, tree = _setup(4, radix=True)
    req, _ = _finished_req(r2t, alloc, tree, list(range(1, 9)), [60, 61, 62], 4)  # 10 KV
    _release(req, tree, alloc, r2t, checkpoint=True)
    assert tree.total_size() == 8, "only whole pages enter the tree"
    assert alloc.available_size() == 64 - 8, "the partial last page went back to the allocator"


@pytest.mark.radix
def test_release_frees_duplicates_of_cached_prefix():
    from zsgl.mem_cache.radix_cache import RadixKey

    r2t, alloc, tree = _setup(1, radix=True)
    prompt = list(range(1, 9))
    tree.insert(InsertParams(key=RadixKey(prompt[:5]), value=alloc.alloc(5)))
    req, _ = _finished_req(r2t, alloc, tree, prompt, [70, 71], 1)  # 9 KV, 5 duplicated
    _release(req, tree, alloc, r2t, checkpoint=True)
    assert tree.total_size() == 9
    assert alloc.available_size() == 64 - 9


@pytest.mark.radix
def test_release_without_checkpoint_caches_nothing():
    r2t, alloc, tree = _setup(1, radix=True)
    req, _ = _finished_req(r2t, alloc, tree, list(range(1, 8)), [50, 51], 1)
    _release(req, tree, alloc, r2t, checkpoint=False)
    assert tree.total_size() == 0
    assert alloc.available_size() == 64 and r2t.available_size() == 4


@pytest.mark.radix
def test_evict_from_tree_cache_only_evicts_the_shortfall():
    from zsgl.mem_cache.common import evict_from_tree_cache
    from zsgl.mem_cache.radix_cache import RadixKey

    r2t, alloc, tree = _setup(1, radix=True, size=20)
    for i in range(4):
        tree.insert(
            InsertParams(key=RadixKey([100 * i + j for j in range(5)]), value=alloc.alloc(5))
        )
    assert alloc.available_size() == 0
    evict_from_tree_cache(tree, alloc, 3)
    assert alloc.available_size() == 5 and tree.total_size() == 15, "one 5-token leaf evicted"
    evict_from_tree_cache(tree, alloc, 5)
    assert tree.total_size() == 15, "already enough free: nothing evicted"
