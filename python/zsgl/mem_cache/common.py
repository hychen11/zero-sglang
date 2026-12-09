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

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from zsgl.managers.schedule_batch import Req, ScheduleBatch
    from zsgl.mem_cache.base_prefix_cache import BasePrefixCache

_TODO = "Stage 7b: written by the owner (see ROADMAP.md)"


def evict_from_tree_cache(tree_cache: BasePrefixCache, allocator, num_tokens: int) -> None:
    """If fewer than ``num_tokens`` slots are free, evict the shortfall from the tree."""
    raise NotImplementedError(_TODO)


def alloc_token_slots(tree_cache: BasePrefixCache, allocator, num_tokens: int) -> torch.Tensor:
    """Evict if needed, then ``allocator.alloc(num_tokens)``; raise ``RuntimeError`` on OOM."""
    raise NotImplementedError(_TODO)


def alloc_for_extend(batch: ScheduleBatch) -> torch.Tensor:
    """For an EXTEND batch: give every request without a row a ``req_to_token`` row, write its
    ``prefix_indices`` into the row, allocate slots for the new tokens (page-aware), write them
    after the prefix, update ``req.kv_allocated_len``; return ``out_cache_loc`` (concatenated
    new slots, request order)."""
    raise NotImplementedError(_TODO)


def alloc_for_decode(batch: ScheduleBatch) -> torch.Tensor:
    """For a DECODE batch: one new slot per request at position ``seq_len - 1``, written into
    the row; return ``out_cache_loc``."""
    raise NotImplementedError(_TODO)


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
    raise NotImplementedError(_TODO)
