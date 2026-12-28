"""Glue between the scheduler, the allocators and the prefix cache (S7b) -- 👤 OWNER-WRITTEN.

Upstream: ``sglang/srt/mem_cache/common.py`` (``evict_from_tree_cache``, ``alloc_token_slots``,
``alloc_paged_token_slots_extend``, ``alloc_for_extend``, ``alloc_for_decode``,
``release_kv_cache``). These are suggested seams; the owner may restructure them as long as
the scheduler-level red tests (``tests/managers``) pass.

Red tests: ``tests/mem_cache/test_common.py`` (``pytest --run-glue``, plus ``--run-kv`` /
``--run-radix`` for the parts they use).

Request fields involved (see ``zsgl.managers.schedule_batch.Req``): ``req_pool_idx``,
``kv_indices`` (view of the request's ``req_to_token`` row), ``prefix_indices``,
``kv_allocated_len``, ``cache_protected_len``, ``last_node``.
"""

from __future__ import annotations

from math import ceil
from typing import TYPE_CHECKING

import torch

from zsgl.mem_cache.base_prefix_cache import EvictParams

if TYPE_CHECKING:
    from zsgl.managers.schedule_batch import Req, ScheduleBatch
    from zsgl.mem_cache.base_prefix_cache import BasePrefixCache

_TODO = "Stage 7b: written by the owner (see ROADMAP.md)"


def evict_from_tree_cache(tree_cache: BasePrefixCache, allocator, num_tokens: int) -> None:
    """If fewer than ``num_tokens`` slots are free, evict the shortfall from the tree."""
    shortfall = num_tokens - allocator.available_size()
    if shortfall > 0:
        tree_cache.evict(EvictParams(num_tokens=shortfall))


def alloc_token_slots(tree_cache: BasePrefixCache, allocator, num_tokens: int) -> torch.Tensor:
    """Evict if needed, then ``allocator.alloc(num_tokens)``; raise ``RuntimeError`` on OOM."""
    evict_from_tree_cache(tree_cache, allocator, num_tokens)
    slots = allocator.alloc(num_tokens)
    if slots is None:
        raise RuntimeError("out of KV slots")
    return slots


def alloc_for_extend(batch: ScheduleBatch) -> torch.Tensor:
    """For an EXTEND batch: give every request without a row a ``req_to_token`` row, write its
    ``prefix_indices`` into the row, allocate slots for the new tokens (page-aware), write them
    after the prefix, update ``req.kv_allocated_len``; return ``out_cache_loc`` (concatenated
    new slots, request order)."""
    out_cache_loc = []
    pool = batch.req_to_token_pool
    allocator = batch.token_to_kv_pool_allocator
    page_size = allocator.page_size
    tree_cache = batch.tree_cache
    for req in batch.reqs:
        if req.req_pool_idx is None:
            rows = pool.alloc()
            if rows is None:
                raise RuntimeError("out of req_to_token rows")
            req.req_pool_idx = rows[0]
            req.kv_indices = pool.req_to_token[req.req_pool_idx]
        prefix_len = len(req.prefix_indices)
        end = prefix_len + req.extend_input_len
        req.kv_indices[:prefix_len] = req.prefix_indices

        if page_size == 1:
            slots = alloc_token_slots(tree_cache, allocator, req.extend_input_len)
        else:
            new_pages = ceil(end / page_size) - ceil(prefix_len / page_size)
            evict_from_tree_cache(tree_cache, allocator, new_pages * page_size)
            last_loc = int(req.kv_indices[prefix_len - 1]) if prefix_len > 0 else -1
            slots = allocator.alloc_extend(
                torch.tensor([prefix_len]),
                torch.tensor([end]),
                torch.tensor([last_loc]),
                req.extend_input_len,
            )

            if slots is None:
                raise RuntimeError("out of KV slots")
        req.kv_indices[prefix_len:end] = slots
        req.kv_allocated_len = end
        out_cache_loc.append(slots)
    return torch.cat(out_cache_loc)


def alloc_for_decode(batch: ScheduleBatch) -> torch.Tensor:
    """For a DECODE batch: one new slot per request at position ``seq_len - 1``, written into
    the row; return ``out_cache_loc``."""
    out_cache_loc = []
    allocator = batch.token_to_kv_pool_allocator
    page_size = allocator.page_size
    tree_cache = batch.tree_cache
    for req in batch.reqs:
        pos = req.kv_allocated_len
        if page_size == 1:
            slots = alloc_token_slots(tree_cache, allocator, 1)
        else:
            if pos % page_size == 0:
                evict_from_tree_cache(tree_cache, allocator, page_size)
            last_loc = int(req.kv_indices[pos - 1])
            slots = allocator.alloc_decode(
                torch.tensor([pos + 1]),
                torch.tensor([last_loc]),
            )

            if slots is None:
                raise RuntimeError("out of KV slots")
        req.kv_indices[pos] = slots[0]
        req.kv_allocated_len = pos + 1
        out_cache_loc.append(slots)
    return torch.cat(out_cache_loc)


def release_kv_cache(
    req: Req, tree_cache: BasePrefixCache, allocator, req_to_token_pool, *, checkpoint: bool = True
) -> None:
    """A request is done (finished, or aborted with ``checkpoint=False``):

    1. if ``checkpoint``: ``tree_cache.checkpoint(req, up_to=<tokens whose KV is computed>)``;
    2. free ``req.kv_indices[req.cache_protected_len : req.kv_allocated_len]`` (what the tree
       does not own, including a partial last page);
    3. unlock ``req.last_node``; free the ``req_to_token`` row; reset the request's KV fields.

    Old upstream name: ``cache_finished_req``.
    """
    if req.kv_indices is not None:
        if checkpoint:
            # Updates req.cache_protected_len in place, so it must run before the free below.
            tree_cache.checkpoint(req, up_to=req.kv_allocated_len)
        # [:cache_protected_len] belongs to the cache (whole pages it kept, or a prefix hit);
        # free only the rest. ChunkCache keeps nothing, so there it is 0 and everything is freed.
        allocator.free(req.kv_indices[req.cache_protected_len : req.kv_allocated_len])
    if req.last_node is not None:
        tree_cache.dec_lock_ref(req.last_node)
    if req.req_pool_idx is not None:
        req_to_token_pool.free(req.req_pool_idx)
    req.reset_kv()
