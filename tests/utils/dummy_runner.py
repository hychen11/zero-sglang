"""A model-free ModelRunner for CPU scheduler tests (S4 / S6 / S7b red tests).

It uses the owner's real S5 pools / allocators (built by ``init_memory_pool``) but replaces
the transformer with a deterministic function of the *whole* token sequence:

    next_token = dummy_next_token(tokens read back through req_to_token -> KV slots)

On every forward it writes each new token id into a per-slot table at ``out_cache_loc`` and
then reads every request's sequence back via ``req_to_token[req_pool_idx, :seq_len]``. So if
the scheduler / allocator / radix tree puts KV in the wrong place, reuses a slot that another
live request still needs, or hands out the reserved slot 0, the read-back sequence differs
from the real one and the output tokens diverge from ``reference_generate``. It also asserts
the paged layout invariant (position j at in-page offset j % page_size).

``forward_log`` records every forward (mode, batch size, prefix and extend lengths, rids).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import torch

from zsgl.server_args import ServerArgs

_MOD = (1 << 61) - 1


def dummy_next_token(tokens: list[int], vocab_size: int) -> int:
    h = 0
    for t in tokens:
        h = (h * 1_000_003 + t + 1) % _MOD
    return h % vocab_size


def reference_generate(
    prompt: list[int],
    max_new_tokens: int,
    vocab_size: int,
    eos_token_ids=(),
    ignore_eos: bool = False,
    stop_token_ids=(),
) -> tuple[list[int], str]:
    """What a correct engine must output for ``prompt`` with the dummy model (greedy)."""
    seq, out = list(prompt), []
    while True:
        tok = dummy_next_token(seq, vocab_size)
        out.append(tok)
        seq.append(tok)
        if len(out) >= max_new_tokens:
            return out, "length"
        if tok in stop_token_ids or (not ignore_eos and tok in eos_token_ids):
            return out, "stop"


@dataclass
class ForwardRecord:
    mode: str  # "extend" | "decode"
    batch_size: int
    prefix_lens: list[int] = field(default_factory=list)
    extend_lens: list[int] = field(default_factory=list)
    seq_lens: list[int] = field(default_factory=list)
    req_pool_indices: list[int] = field(default_factory=list)


class DummyModelRunner:
    def __init__(
        self,
        server_args: ServerArgs,
        vocab_size: int = 1000,
        eos_token_ids: tuple[int, ...] = (0,),
        context_len: int = 4096,
    ) -> None:
        self.server_args = server_args
        self.device = torch.device("cpu")
        self.page_size = server_args.page_size
        self.model_config = SimpleNamespace(
            vocab_size=vocab_size, eos_token_ids=list(eos_token_ids), context_len=context_len
        )
        self.attn_backend = None
        self.req_to_token_pool = None
        self.token_to_kv_pool = None
        self.token_to_kv_pool_allocator = None
        self.max_total_num_tokens = 0
        self.forward_log: list[ForwardRecord] = []
        self.slot_tokens: torch.Tensor | None = None

    def init_memory_pool(self) -> None:
        from zsgl.mem_cache.allocator import PagedTokenToKVPoolAllocator, TokenToKVPoolAllocator
        from zsgl.mem_cache.memory_pool import ReqToTokenPool

        sa = self.server_args
        assert sa.max_total_tokens is not None
        n = sa.max_total_tokens // self.page_size * self.page_size
        self.max_total_num_tokens = n
        ctx = min(sa.context_length or self.model_config.context_len, self.model_config.context_len)
        self.req_to_token_pool = ReqToTokenPool(sa.max_running_requests, ctx, self.device)
        if self.page_size == 1:
            self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(n, self.device)
        else:
            self.token_to_kv_pool_allocator = PagedTokenToKVPoolAllocator(
                n, self.page_size, self.device
            )
        self.slot_tokens = torch.full((n + self.page_size,), -1, dtype=torch.int64)

    def forward(self, fb):
        assert fb.out_cache_loc is not None and len(fb.out_cache_loc) == fb.num_tokens
        loc = fb.out_cache_loc.to(torch.int64)
        top = self.max_total_num_tokens + self.page_size
        assert bool(((loc >= self.page_size) & (loc < top)).all()), (
            f"out_cache_loc outside the usable slots [{self.page_size}, {top}): {loc.tolist()}"
        )
        assert len(set(loc.tolist())) == len(loc), "two new tokens got the same KV slot"
        self.slot_tokens[loc] = fb.input_ids.to(torch.int64)
        mode = "decode" if fb.forward_mode.is_decode() else "extend"
        self.forward_log.append(
            ForwardRecord(
                mode,
                fb.batch_size,
                list(fb.extend_prefix_lens_cpu),
                list(fb.extend_seq_lens_cpu),
                list(fb.seq_lens_cpu),
                fb.req_pool_indices.tolist(),
            )
        )
        next_ids = []
        for i in range(fb.batch_size):
            row = self.req_to_token_pool.req_to_token[fb.req_pool_indices[i], : fb.seq_lens_cpu[i]]
            row = row.to(torch.int64)
            if self.page_size > 1:
                offs = torch.arange(len(row)) % self.page_size
                assert torch.equal(row % self.page_size, offs), (
                    "paged layout broken: position j must sit at in-page offset j % page_size"
                )
            toks = self.slot_tokens[row].tolist()
            assert -1 not in toks, "a position points at a KV slot that was never written"
            next_ids.append(dummy_next_token(toks, self.model_config.vocab_size))
        return SimpleNamespace(next_token_ids=torch.tensor(next_ids, dtype=torch.int64))

    def sample(self, logits_output, fb) -> torch.Tensor:
        return logits_output.next_token_ids


def make_scheduler(
    page_size: int = 1,
    disable_radix_cache: bool = True,
    max_total_tokens: int = 4096,
    max_running_requests: int = 16,
    chunked_prefill_size: int | None = None,
    max_prefill_tokens: int = 4096,
    context_length: int = 1024,
    vocab_size: int = 1000,
    eos_token_ids: tuple[int, ...] = (0,),
):
    """A ``Scheduler`` over the owner's pools and a ``DummyModelRunner``; returns both."""
    from zsgl.managers.scheduler import Scheduler

    sa = ServerArgs(
        device="cpu",
        engine="scheduler",
        page_size=page_size,
        disable_radix_cache=disable_radix_cache,
        max_total_tokens=max_total_tokens,
        max_running_requests=max_running_requests,
        chunked_prefill_size=chunked_prefill_size,
        max_prefill_tokens=max_prefill_tokens,
        context_length=context_length,
    )
    runner = DummyModelRunner(sa, vocab_size, eos_token_ids, context_len=context_length)
    runner.init_memory_pool()
    return Scheduler(sa, runner), runner
