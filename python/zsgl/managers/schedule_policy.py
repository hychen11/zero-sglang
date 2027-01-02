"""Admission of waiting requests into a prefill batch (S4 / S6) -- 👤 OWNER-WRITTEN.

Upstream: ``sglang/srt/managers/schedule_policy.py`` (``SchedulePolicy``, ``PrefillAdder``,
``AddReqResult``).

Red tests: ``tests/managers/test_schedule_policy.py`` and the scheduler tests
(``pytest --run-sched``; chunked prefill also ``--run-chunked``).

Budgets ``PrefillAdder`` must respect when admitting a request:

* ``rem_input_tokens``: new (non-cached) prefill tokens this step (``--max-prefill-tokens``);
  the first request of a step may exceed it only when chunking is off.
* ``rem_chunk_tokens``: with chunked prefill (``--chunked-prefill-size``), a request whose
  extend does not fit is cut to the remaining chunk budget (page-aligned) and becomes
  ``new_chunked_req``.
* ``rem_total_tokens``: KV slots available now (free + evictable from the tree) minus what
  already-running and already-admitted requests may still need until they finish
  (their remaining ``max_new_tokens`` times ``new_token_ratio``). With the default ratio 1.0
  no running request can ever run out of KV, so the scheduler needs no retraction.
  With ``page_size > 1`` count every request's need in whole pages (round up, upstream
  ``ceil_paged_tokens``), since its last page is allocated whole.

While ``chunked_req`` is pending every step is a prefill step (its next chunk plus whatever
else fits the chunk budget); decoding resumes once no prefill batch is produced (upstream
behaviour without mixed chunking).
"""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from zsgl.managers.schedule_batch import Req, ScheduleBatch
    from zsgl.mem_cache.base_prefix_cache import BasePrefixCache

_TODO = "Stage 4: written by the owner (see ROADMAP.md)"


class SchedulePolicy:
    """Orders the waiting queue. ``"fcfs"`` (arrival order) is required; ``"lpm"`` (longest
    cached prefix first, upstream ``CacheAwarePolicy.LPM``) is optional."""

    def __init__(self, policy: str, tree_cache: BasePrefixCache) -> None:
        self.policy = policy
        self.tree_cache = tree_cache

    def calc_priority(self, waiting_queue: list[Req]) -> None:
        """Reorder ``waiting_queue`` in place."""
        if self.policy == "fcfs":
            return
        elif self.policy == "lpm":
            for req in waiting_queue:
                req.init_next_round_input(self.tree_cache)
            waiting_queue.sort(key=lambda r: len(r.prefix_indices), reverse=True)
        else:
            raise NotImplementedError(f"schedule policy {self.policy!r}")


class AddReqResult(Enum):
    CONTINUE = auto()  # admitted (or skipped); keep trying the next request
    NO_TOKEN = auto()  # out of KV / prefill budget; stop for this step
    OTHER = auto()  # stop for another reason (e.g. a chunk was produced)


class PrefillAdder:
    def __init__(
        self,
        page_size: int,
        tree_cache: BasePrefixCache,
        token_to_kv_pool_allocator,
        running_batch: ScheduleBatch | None,
        new_token_ratio: float,
        rem_input_tokens: int,
        rem_chunk_tokens: int | None,
    ) -> None:
        """Attributes: ``can_run_list`` (admitted requests, in order), ``new_chunked_req``."""
        self.page_size = page_size
        self.tree_cache = tree_cache
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.running_batch = running_batch
        self.new_token_ratio = new_token_ratio
        self.rem_input_tokens = rem_input_tokens
        self.rem_chunk_tokens = rem_chunk_tokens

        self.can_run_list: list[Req] = []
        self.new_chunked_req: Req | None = None

        self.reserved_tokens = 0
        if running_batch is not None:
            for r in running_batch.reqs:
                if not r.finished():
                    rem = r.sampling_params.max_new_tokens - len(r.output_ids)
                    start = r.kv_allocated_len
                    end = start + int(rem * self.new_token_ratio)
                    self.reserved_tokens += (
                        (end + self.page_size - 1) // self.page_size
                        - (start + self.page_size - 1) // self.page_size
                    ) * self.page_size

    @property
    def rem_total_tokens(self) -> int:
        return (
            self.token_to_kv_pool_allocator.available_size()
            + self.tree_cache.evictable_size()
            - self.reserved_tokens
        )

    def add_chunked_req(self, req: Req) -> Req | None:
        """Continue a chunked request: admit its next chunk; return it if still unfinished
        after this chunk, else ``None``."""
        # Everything computed so far is the prefix of the next chunk. Read it again each time:
        # checkpoint may have rewritten kv_indices. Clone, since kv_indices is a view of the row.
        req.prefix_indices = req.kv_indices[: req.kv_allocated_len].clone()
        prompt_start = req.kv_allocated_len
        prompt_end = len(req.fill_ids)

        remaining = prompt_end - prompt_start
        chunk_len = remaining
        budget = min(self.rem_chunk_tokens, self.rem_input_tokens)
        if remaining > budget:
            chunk_end = (prompt_start + budget) // self.page_size * self.page_size
            chunk_len = chunk_end - prompt_start
        req.extend_input_len = chunk_len

        # The adder is new in every step, so reserve the rest of the prompt + output again.
        rem = req.sampling_params.max_new_tokens - len(req.output_ids)
        end = prompt_end + int((rem - 1) * self.new_token_ratio)
        self.reserved_tokens += (
            (end + self.page_size - 1) // self.page_size
            - (prompt_start + self.page_size - 1) // self.page_size
        ) * self.page_size

        # No inc_lock_ref: the request still holds its lock from add_one_req / checkpoint.
        self.can_run_list.append(req)
        self.rem_input_tokens -= chunk_len
        self.rem_chunk_tokens -= chunk_len

        return req if chunk_len < remaining else None

    def add_one_req(self, req: Req, has_chunked_req: bool = False) -> AddReqResult:
        """Try to admit ``req`` (after ``init_next_round_input``); lock its prefix node when
        admitted."""
        prompt_start = len(req.prefix_indices)
        prompt_end = prompt_start + req.extend_input_len

        # chunk_len: how many tokens to compute in this step
        chunk_len = req.extend_input_len
        if self.rem_chunk_tokens is None:
            if self.can_run_list and chunk_len > self.rem_input_tokens:
                return AddReqResult.NO_TOKEN
        else:
            budget = min(self.rem_input_tokens, self.rem_chunk_tokens)
            if chunk_len > budget:
                # at most one unfinished chunked request at a time
                if has_chunked_req:
                    return AddReqResult.OTHER
                chunk_end = (prompt_start + budget) // self.page_size * self.page_size
                chunk_len = chunk_end - prompt_start
                if chunk_len <= 0:
                    return AddReqResult.OTHER
        is_cut = chunk_len < req.extend_input_len

        # Reserve for the worst case (full prompt + max_new_tokens): output length is unknown
        # and there is no retraction. The last output token needs no KV slot, hence rem - 1.
        rem = req.sampling_params.max_new_tokens - len(req.output_ids)
        end = prompt_end + int((rem - 1) * self.new_token_ratio)
        need = (
            (end + self.page_size - 1) // self.page_size
            - (prompt_start + self.page_size - 1) // self.page_size
        ) * self.page_size
        if need > self.rem_total_tokens:
            return AddReqResult.NO_TOKEN
        self.tree_cache.inc_lock_ref(req.last_node)
        if need > self.rem_total_tokens:
            self.tree_cache.dec_lock_ref(req.last_node)
            return AddReqResult.NO_TOKEN

        # admitted: compute only chunk_len tokens in this step
        req.extend_input_len = chunk_len
        self.can_run_list.append(req)
        self.rem_input_tokens -= chunk_len
        if self.rem_chunk_tokens is not None:
            self.rem_chunk_tokens -= chunk_len
        self.reserved_tokens += need

        if is_cut:
            self.new_chunked_req = req
            return AddReqResult.OTHER
        return AddReqResult.CONTINUE
