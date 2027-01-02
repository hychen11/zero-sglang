"""The batching scheduler (S4 / S6 / S7b), implementing ``EngineProtocol``.

Upstream: ``sglang/srt/managers/scheduler.py``. One ``step()`` is one iteration of upstream's
``event_loop_normal``::

    batch = get_next_batch_to_run()      # 👤 prefill first, else decode
    result = run_batch(batch)            # 🤖 ForwardBatch -> model -> sample
    process_batch_result(batch, result)  # 👤 append tokens, finish, free, stream

Ownership:

* 🤖 agent: ``__init__`` (wiring), ``add_request``, ``step``, ``has_unfinished``,
  ``run_batch``, ``stream_output``, ``check_memory``.
* 👤 owner: ``get_next_batch_to_run``, ``get_new_batch_prefill``, ``update_running_batch``,
  ``process_batch_result``, ``abort`` (plus everything they call in ``schedule_batch.py``,
  ``schedule_policy.py`` and ``mem_cache/``).

Red tests: ``tests/managers/test_scheduler.py`` (``pytest --run-sched``; add ``--run-kv``,
``--run-radix``, ``--run-chunked``, ``--run-glue`` as the parts land, or ``--run-owner``).

State the owner's methods work with:

* ``waiting_queue``: admitted-by-``add_request`` but not yet prefilled ``Req`` s (FIFO order)
* ``running_batch``: ``ScheduleBatch`` of requests in the decode phase (may be empty)
* ``chunked_req``: the request whose prompt is being prefilled chunk by chunk (S6), or None
* ``tree_cache``: ``RadixCache`` or, with ``--disable-radix-cache``, ``ChunkCache``
* call ``self.stream_output(req)`` once for every token appended to ``req.output_ids``
  (after ``req.check_finished()``). Aborted requests produce no output.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from zsgl.engine_protocol import GenerateRequest, StepOutput
from zsgl.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
from zsgl.managers.schedule_policy import AddReqResult, PrefillAdder
from zsgl.mem_cache.common import release_kv_cache
from zsgl.model_executor.forward_batch_info import ForwardBatch
from zsgl.sampling.sampling_params import SamplingParams
from zsgl.server_args import ServerArgs

logger = logging.getLogger(__name__)

_TODO = "Stage 4: written by the owner (see ROADMAP.md)"


@dataclass
class GenerationBatchResult:
    next_token_ids: list[int]  # one per request of the batch, in batch order


class Scheduler:
    def __init__(self, server_args: ServerArgs, model_runner) -> None:
        """``model_runner`` must already have run ``init_memory_pool()`` (it provides
        ``req_to_token_pool``, ``token_to_kv_pool_allocator``, ``model_config``, ``device``,
        ``forward`` and ``sample``)."""
        from zsgl.managers.schedule_policy import SchedulePolicy

        self.server_args = server_args
        self.model_runner = model_runner
        self.model_config = model_runner.model_config
        self.device = model_runner.device
        self.page_size = server_args.page_size
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool_allocator = model_runner.token_to_kv_pool_allocator
        assert self.req_to_token_pool is not None, "call model_runner.init_memory_pool() first"
        self.max_total_num_tokens = model_runner.max_total_num_tokens
        self.max_running_requests = server_args.max_running_requests
        self.max_prefill_tokens = server_args.max_prefill_tokens
        self.chunked_prefill_size = server_args.chunked_prefill_size
        self.max_req_len = self.req_to_token_pool.max_context_len - 1

        if server_args.disable_radix_cache:
            from zsgl.mem_cache.chunk_cache import ChunkCache

            self.tree_cache = ChunkCache(self.token_to_kv_pool_allocator, self.page_size)
        else:
            from zsgl.mem_cache.radix_cache import RadixCache

            self.tree_cache = RadixCache(
                self.token_to_kv_pool_allocator, self.page_size, server_args.radix_eviction_policy
            )
        self.policy = SchedulePolicy(server_args.schedule_policy, self.tree_cache)

        self.waiting_queue: list[Req] = []
        self.running_batch: ScheduleBatch = self._new_batch([])
        self.chunked_req: Req | None = None
        self.cur_batch: ScheduleBatch | None = None
        self.last_batch: ScheduleBatch | None = None
        self.new_token_ratio = 1.0
        self.forward_ct = 0
        self._outputs: list[StepOutput] = []
        self._streamed_len: dict[str, int] = {}

    # ------------------------------------------------------------------ agent helpers

    def _new_batch(self, reqs: list[Req]) -> ScheduleBatch:
        return ScheduleBatch.init_new(
            reqs,
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config.vocab_size,
            self.device,
        )

    def add_request(self, req: GenerateRequest) -> None:
        """``handle_generate_request``: validate, build a ``Req``, append to ``waiting_queue``."""
        if not req.input_ids:
            raise ValueError("input_ids must not be empty")
        known = {r.rid for r in self.waiting_queue} | {r.rid for r in self.running_batch.reqs}
        if self.chunked_req is not None:
            known.add(self.chunked_req.rid)
        if req.rid in known:
            raise ValueError(f"duplicate rid {req.rid!r}")
        max_new = min(req.max_new_tokens, self.max_req_len - len(req.input_ids))
        if max_new < 1:
            raise ValueError(
                f"prompt of {len(req.input_ids)} tokens leaves no room under the context "
                f"length {self.max_req_len}"
            )
        # PrefillAdder reserves KV for the whole request, so one that exceeds the pool would
        # never be admitted and would block the queue. The last output token needs no slot.
        kv_need = len(req.input_ids) + max_new - 1
        if kv_need > self.max_total_num_tokens:
            raise ValueError(
                f"request needs {kv_need} KV slots (prompt {len(req.input_ids)} + "
                f"max_new_tokens {max_new} - 1), more than the pool has "
                f"({self.max_total_num_tokens})"
            )
        sp = SamplingParams(
            max_new_tokens=max_new,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            stop_token_ids=req.stop_token_ids,
            ignore_eos=req.ignore_eos,
        )
        sp.verify()
        self._streamed_len.pop(req.rid, None)  # an aborted request may have left a count
        self.waiting_queue.append(Req(req.rid, req.input_ids, sp, self.model_config.eos_token_ids))

    def step(self) -> list[StepOutput]:
        self._outputs = []
        batch = self.get_next_batch_to_run()
        self.cur_batch = batch
        if batch is not None and not batch.is_empty():
            result = self.run_batch(batch)
            self.process_batch_result(batch, result)
        self.last_batch = batch
        return self._outputs

    def has_unfinished(self) -> bool:
        """Any waiting, chunked, running, or just-prefilled request (still in ``last_batch``
        until the next ``get_next_batch_to_run`` merges it) that has not finished. Finished
        requests the owner has not filtered out yet do not count."""
        if self.waiting_queue or self.chunked_req is not None:
            return True
        batches = [self.running_batch, self.last_batch]
        return any(not r.finished() for b in batches if b is not None for r in b.reqs)

    def run_batch(self, batch: ScheduleBatch) -> GenerationBatchResult:
        """Model forward + sampling for a prepared batch (upstream
        ``TpModelWorker.forward_batch_generation``). Samples one token per request, including a
        chunked request whose prompt is not finished (the owner ignores that token)."""
        fb = ForwardBatch.init_new(batch, self.model_runner)
        logits_output = self.model_runner.forward(fb)
        next_ids = self.model_runner.sample(logits_output, fb)
        self.forward_ct += 1
        return GenerationBatchResult(next_token_ids=[int(t) for t in next_ids.tolist()])

    def stream_output(self, req: Req) -> None:
        """Emit the tokens of ``req.output_ids`` not streamed yet (owner calls this after
        appending a token and running ``check_finished``)."""
        sent = self._streamed_len.get(req.rid, 0)
        new = req.output_ids[sent:]
        finished = req.finished()
        reason = req.finished_reason.reason if finished else None
        for i, tok in enumerate(new):
            last = i == len(new) - 1
            self._outputs.append(
                StepOutput(req.rid, tok, finished and last, reason if last else None)
            )
        self._streamed_len[req.rid] = len(req.output_ids)
        if finished:
            self._streamed_len.pop(req.rid, None)

    def check_memory(self) -> None:
        """When idle, every KV slot is either free or owned by the tree and no row is taken
        (upstream ``check_memory`` / ``self_check_during_idle``). Raises ``AssertionError``."""
        assert not self.has_unfinished(), "check_memory() is only meaningful when idle"
        free = self.token_to_kv_pool_allocator.available_size()
        cached = self.tree_cache.total_size()
        assert free + cached == self.max_total_num_tokens, (
            f"KV leak: free {free} + cached {cached} != total {self.max_total_num_tokens}"
        )
        assert self.tree_cache.protected_size() == 0, "tree nodes still locked while idle"
        rows = self.req_to_token_pool.available_size()
        assert rows == self.req_to_token_pool.size, (
            f"req_to_token rows leaked: {self.req_to_token_pool.size - rows}"
        )

    # ------------------------------------------------------------------ owner (S4 / S6 / S7b)

    def get_next_batch_to_run(self) -> ScheduleBatch | None:
        """Prefill first: if ``get_new_batch_prefill()`` yields a batch, run it (merge the
        previous prefill batch's finished-prefill requests into ``running_batch`` first);
        otherwise run a decode step of ``running_batch`` via ``update_running_batch``."""
        new_batch = self.get_new_batch_prefill()
        if new_batch is None:
            return self.update_running_batch(self.running_batch)
        else:
            self.running_batch.merge_batch(new_batch)
            # A request whose prompt is not finished must not be decoded yet.
            self.running_batch.filter_batch(chunked_req_to_exclude=self.chunked_req)
            return new_batch

    def get_new_batch_prefill(self) -> ScheduleBatch | None:
        """Admit waiting requests (and the next chunk of ``chunked_req``) with a
        ``PrefillAdder`` under the running-request, prefill-token, chunk and KV budgets;
        return a prepared EXTEND batch or ``None``."""
        if not self.waiting_queue and not self.chunked_req:
            return None

        # Drop finished requests so they free their max_running_requests slots.
        self.running_batch.filter_batch()

        self.policy.calc_priority(self.waiting_queue)
        adder = PrefillAdder(
            self.page_size,
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            self.running_batch,
            self.new_token_ratio,
            self.max_prefill_tokens,
            self.chunked_prefill_size,
        )
        # Continue the unfinished request first. It is in can_run_list but not in waiting_queue.
        num_chunked = 0
        if self.chunked_req is not None:
            self.chunked_req = adder.add_chunked_req(self.chunked_req)
            num_chunked = 1

        for req in self.waiting_queue:
            if (
                self.running_batch.batch_size() + len(adder.can_run_list)
                >= self.max_running_requests
            ):
                break
            req.init_next_round_input(self.tree_cache)
            # judge if req can fit in KV
            if adder.add_one_req(req, self.chunked_req is not None) != AddReqResult.CONTINUE:
                break

        if not adder.can_run_list:
            return None

        self.waiting_queue = self.waiting_queue[len(adder.can_run_list) - num_chunked :]
        if adder.new_chunked_req is not None:
            self.chunked_req = adder.new_chunked_req

        batch = self._new_batch(adder.can_run_list)
        batch.prepare_for_extend()
        return batch

    def update_running_batch(self, batch: ScheduleBatch) -> ScheduleBatch | None:
        """Drop finished requests and ``prepare_for_decode``; ``None`` if nothing is left."""
        batch.filter_batch()
        if batch.is_empty():
            return None
        batch.prepare_for_decode()
        return batch

    def process_batch_result(self, batch: ScheduleBatch, result: GenerationBatchResult) -> None:
        """Append each request's sampled token (skipping a still-chunked request), run
        ``check_finished``, ``stream_output``; release finished requests' KV
        (``release_kv_cache``); checkpoint a chunked request's prefix (S6/S7b)."""
        for req, token in zip(batch.reqs, result.next_token_ids, strict=True):
            # Prompt not finished: the sampled token is meaningless, only cache the KV so far.
            if req is self.chunked_req:
                self.tree_cache.checkpoint(req, up_to=req.kv_allocated_len)
                continue
            req.output_ids.append(token)
            req.check_finished()
            self.stream_output(req)
            if req.finished():
                req.fill_ids = req.origin_input_ids + req.output_ids
                release_kv_cache(
                    req, self.tree_cache, self.token_to_kv_pool_allocator, self.req_to_token_pool
                )
        # Finished requests stay in running_batch until the next step's filter_batch().

    def abort(self, rid: str) -> None:
        """Abort a waiting, chunked or running request: mark it ``FINISH_ABORT``, release its
        KV without checkpointing and never schedule it again. Produces no ``StepOutput``
        (same as ``StubEngine``). Unknown rids are ignored."""
        for i, req in enumerate(self.waiting_queue):
            if req.rid == rid:
                req.finished_reason = FINISH_ABORT()
                del self.waiting_queue[i]
                return
        req = self.chunked_req
        if req is not None and req.rid == rid:
            req.finished_reason = FINISH_ABORT()
            release_kv_cache(
                req,
                self.tree_cache,
                self.token_to_kv_pool_allocator,
                self.req_to_token_pool,
                checkpoint=False,
            )
            self.chunked_req = None
            return
        for batch in (self.running_batch, self.last_batch):
            if batch is None:
                continue
            for req in batch.reqs:
                if req.rid == rid and not req.finished():
                    req.finished_reason = FINISH_ABORT()
                    self._streamed_len.pop(rid, None)
                    release_kv_cache(
                        req,
                        self.tree_cache,
                        self.token_to_kv_pool_allocator,
                        self.req_to_token_pool,
                        checkpoint=False,
                    )
                    return
