"""Requests and scheduler-side batches (upstream ``sglang/srt/managers/schedule_batch.py``).

Ownership in this file:

* 🤖 agent: ``Req`` fields, ``Req.check_finished``, finish reasons, ``ScheduleBatch`` fields,
  ``init_new``, ``batch_size``, ``is_empty``, ``sampling_info``.
* 👤 owner (S4 / S6 / S7b): ``Req.init_next_round_input`` and the ``ScheduleBatch`` methods
  ``prepare_for_extend``, ``prepare_for_decode``, ``filter_batch``, ``merge_batch``.

Red tests: ``tests/managers`` (``pytest --run-sched``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from zsgl.mem_cache.base_prefix_cache import MatchPrefixParams
from zsgl.mem_cache.common import alloc_for_decode, alloc_for_extend
from zsgl.mem_cache.radix_cache import RadixKey
from zsgl.model_executor.forward_batch_info import ForwardMode
from zsgl.sampling.sampling_batch_info import SamplingBatchInfo
from zsgl.sampling.sampling_params import SamplingParams

if TYPE_CHECKING:
    from zsgl.mem_cache.base_prefix_cache import BasePrefixCache


# --------------------------------------------------------------------------- finish reasons


class BaseFinishReason:
    reason: str = ""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class FINISH_LENGTH(BaseFinishReason):
    reason = "length"


class FINISH_MATCHED_TOKEN(BaseFinishReason):
    reason = "stop"


class FINISH_ABORT(BaseFinishReason):
    reason = "abort"


# --------------------------------------------------------------------------- Req


class Req:
    """One generation request and all per-request scheduler / KV state."""

    def __init__(
        self,
        rid: str,
        origin_input_ids: list[int],
        sampling_params: SamplingParams,
        eos_token_ids: list[int] | tuple[int, ...] = (),
    ) -> None:
        self.rid = rid
        self.origin_input_ids: list[int] = list(origin_input_ids)
        self.output_ids: list[int] = []
        self.sampling_params = sampling_params
        self.eos_token_ids = set(eos_token_ids)
        self.finished_reason: BaseFinishReason | None = None

        # ---- state the owner's scheduler / KV code reads and writes -------------------
        # prompt + output so far; refreshed by init_next_round_input (ReqLike.fill_ids)
        self.fill_ids: list[int] = []
        # row in ReqToTokenPool, or None when the request holds no row
        self.req_pool_idx: int | None = None
        # view of req_to_token_pool.req_to_token[req_pool_idx] (ReqLike.kv_indices)
        self.kv_indices: torch.Tensor | None = None
        # KV indices of the cached prefix found by match_prefix (len == prefix length)
        self.prefix_indices: torch.Tensor = torch.empty(0, dtype=torch.int64)
        # tokens to compute in the next EXTEND (len(fill_ids) - prefix length, or a chunk)
        self.extend_input_len: int = 0
        # leading positions of the row that hold a KV slot (owned by the tree or the req)
        self.kv_allocated_len: int = 0
        # leading positions whose KV the prefix cache owns (ReqLike.cache_protected_len)
        self.cache_protected_len: int = 0
        # deepest tree node this request holds a lock on (ReqLike.last_node / .lock)
        self.last_node: Any = None
        self.lock: Any = None
        # chunked prefill (S6): > 0 while the prompt is only partly prefilled
        self.is_chunked: int = 0

    # ------------------------------------------------------------------ helpers (agent)

    @property
    def seqlen(self) -> int:
        return len(self.origin_input_ids) + len(self.output_ids)

    def finished(self) -> bool:
        return self.finished_reason is not None

    def check_finished(self) -> None:
        """Set ``finished_reason`` from the latest output token (upstream ``Req.check_finished``).

        Order: length limit, then stop tokens / EOS (EOS ignored with ``ignore_eos``).
        """
        if self.finished():
            return
        sp = self.sampling_params
        if len(self.output_ids) >= sp.max_new_tokens:
            self.finished_reason = FINISH_LENGTH()
            return
        if not self.output_ids:
            return
        last = self.output_ids[-1]
        if last in sp.stop_token_ids or (not sp.ignore_eos and last in self.eos_token_ids):
            self.finished_reason = FINISH_MATCHED_TOKEN()

    def reset_kv(self) -> None:
        """Forget all KV state (back to the ``__init__`` values). Frees nothing: the caller
        must have returned the slots, the row and the lock first (``release_kv_cache``)."""
        self.req_pool_idx = None
        self.kv_indices = None
        self.prefix_indices = torch.empty(0, dtype=torch.int64)
        self.kv_allocated_len = 0
        self.cache_protected_len = 0
        self.last_node = None
        self.lock = None

    def __repr__(self) -> str:
        return (
            f"Req(rid={self.rid!r}, input={len(self.origin_input_ids)}, "
            f"output={len(self.output_ids)}, finished={self.finished_reason})"
        )

    # ------------------------------------------------------------------ owner (S4 / S7b)

    def init_next_round_input(self, tree_cache: BasePrefixCache | None = None) -> None:
        """Prepare the next EXTEND of this request (upstream ``Req.init_next_round_input``).

        Set ``fill_ids = origin_input_ids + output_ids``; with a tree cache, match the
        longest cached prefix of ``fill_ids`` (leave at least one token to compute) and set
        ``prefix_indices`` / ``last_node``; set ``extend_input_len``.
        """
        self.fill_ids = self.origin_input_ids + self.output_ids
        if tree_cache is not None:
            # Leave out the last token: the cache holds KV, not logits, so even on a full hit
            # one token must be computed to sample the next one.
            key = RadixKey(self.fill_ids[:-1])
            m = tree_cache.match_prefix(MatchPrefixParams(key=key))
            self.last_node = m.last_device_node
            self.prefix_indices = tree_cache.path_device_indices(m.last_device_node)
            self.cache_protected_len = m.device_prefix_len
        self.extend_input_len = len(self.fill_ids) - len(self.prefix_indices)


# --------------------------------------------------------------------------- ScheduleBatch


@dataclass
class ScheduleBatch:
    """The requests of one forward pass plus everything ``ForwardBatch.init_new`` reads.

    Filled by ``prepare_for_extend`` / ``prepare_for_decode`` (owner):

    * ``forward_mode``: EXTEND or DECODE
    * ``input_ids``: int64 ``[num_new_tokens]`` -- EXTEND: each request's
      ``fill_ids[prefix:prefix+extend]`` concatenated; DECODE: each request's last token
    * ``req_pool_indices``: int64 ``[bs]``; ``seq_lens``: int64 ``[bs]`` (tokens incl. this step)
    * ``out_cache_loc``: int64 ``[num_new_tokens]`` -- KV slot of every new token
    * ``prefix_lens`` / ``extend_lens``: per-request ints (EXTEND); ``extend_num_tokens``
    """

    reqs: list[Req]
    req_to_token_pool: Any = None
    token_to_kv_pool_allocator: Any = None
    tree_cache: Any = None
    vocab_size: int = 0
    device: str | torch.device = "cpu"

    forward_mode: ForwardMode | None = None
    input_ids: torch.Tensor | None = None
    req_pool_indices: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None
    out_cache_loc: torch.Tensor | None = None
    prefix_lens: list[int] = field(default_factory=list)
    extend_lens: list[int] = field(default_factory=list)
    extend_num_tokens: int = 0

    # ------------------------------------------------------------------ agent helpers

    @classmethod
    def init_new(
        cls,
        reqs: list[Req],
        req_to_token_pool,
        token_to_kv_pool_allocator,
        tree_cache,
        vocab_size: int = 0,
        device: str | torch.device = "cpu",
    ) -> ScheduleBatch:
        return cls(
            list(reqs),
            req_to_token_pool,
            token_to_kv_pool_allocator,
            tree_cache,
            vocab_size,
            device,
        )

    def batch_size(self) -> int:
        return len(self.reqs)

    def is_empty(self) -> bool:
        return len(self.reqs) == 0

    @property
    def sampling_info(self) -> SamplingBatchInfo:
        return SamplingBatchInfo.from_params(
            [r.sampling_params for r in self.reqs], self.vocab_size or 1 << 30, self.device
        )

    # ------------------------------------------------------------------ owner (S4)

    def prepare_for_extend(self) -> None:
        """Turn ``reqs`` (each after ``init_next_round_input``) into an EXTEND step: allocate
        rows / KV slots (``mem_cache.common.alloc_for_extend``) and fill the tensors above."""
        self.forward_mode = ForwardMode.EXTEND
        self.out_cache_loc = alloc_for_extend(self)

        input_ids, seq_lens, req_pool_indices = [], [], []
        self.prefix_lens, self.extend_lens = [], []

        for req in self.reqs:
            prefix_len = len(req.prefix_indices)
            end = prefix_len + req.extend_input_len
            input_ids.extend(req.fill_ids[prefix_len:end])
            seq_lens.append(end)
            req_pool_indices.append(req.req_pool_idx)
            self.prefix_lens.append(prefix_len)
            self.extend_lens.append(req.extend_input_len)
        self.extend_num_tokens = sum(self.extend_lens)
        self.input_ids = torch.tensor(input_ids, dtype=torch.int64, device=self.device)
        self.seq_lens = torch.tensor(seq_lens, dtype=torch.int64, device=self.device)
        self.req_pool_indices = torch.tensor(
            req_pool_indices, dtype=torch.int64, device=self.device
        )

    def prepare_for_decode(self) -> None:
        """Turn the running requests into a DECODE step: one new token each, its slot
        allocated (``alloc_for_decode``), ``seq_lens`` advanced."""
        self.forward_mode = ForwardMode.DECODE
        self.out_cache_loc = alloc_for_decode(self)

        input_ids, seq_lens, req_pool_indices = [], [], []
        self.prefix_lens, self.extend_lens = [], []
        self.extend_num_tokens = 0

        for req in self.reqs:
            input_ids.append(req.output_ids[-1])
            seq_lens.append(req.seqlen)
            req_pool_indices.append(req.req_pool_idx)

        self.input_ids = torch.tensor(input_ids, dtype=torch.int64, device=self.device)
        self.seq_lens = torch.tensor(seq_lens, dtype=torch.int64, device=self.device)
        self.req_pool_indices = torch.tensor(
            req_pool_indices, dtype=torch.int64, device=self.device
        )

    def filter_batch(
        self,
        keep_indices: list[int] | None = None,
        chunked_req_to_exclude: Req | list[Req] | None = None,
    ) -> None:
        """Keep only ``keep_indices`` (default: the unfinished requests, minus
        ``chunked_req_to_exclude``). Only ``reqs`` changes: the next ``prepare_for_*``
        rebuilds the tensors."""
        if keep_indices is not None:
            self.reqs = [self.reqs[idx] for idx in keep_indices]
            return
        if chunked_req_to_exclude is None:
            exclude = []
        elif isinstance(chunked_req_to_exclude, list):
            exclude = chunked_req_to_exclude
        else:
            exclude = [chunked_req_to_exclude]
        self.reqs = [r for r in self.reqs if not r.finished() and r not in exclude]

    def merge_batch(self, other: ScheduleBatch) -> None:
        """Append ``other``'s requests to this batch. Only ``reqs`` changes: the next
        ``prepare_for_decode`` rebuilds the tensors."""
        self.reqs.extend(other.reqs)
