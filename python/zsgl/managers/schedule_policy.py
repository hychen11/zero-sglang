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
        raise NotImplementedError(_TODO)

    def calc_priority(self, waiting_queue: list[Req]) -> None:
        """Reorder ``waiting_queue`` in place."""
        raise NotImplementedError(_TODO)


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
        raise NotImplementedError(_TODO)

    @property
    def rem_total_tokens(self) -> int:
        raise NotImplementedError(_TODO)

    def add_chunked_req(self, req: Req) -> Req | None:
        """Continue a chunked request: admit its next chunk; return it if still unfinished
        after this chunk, else ``None``."""
        raise NotImplementedError(_TODO)

    def add_one_req(self, req: Req, has_chunked_req: bool = False) -> AddReqResult:
        """Try to admit ``req`` (after ``init_next_round_input``); lock its prefix node when
        admitted."""
        raise NotImplementedError(_TODO)
