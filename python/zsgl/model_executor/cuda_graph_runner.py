"""Replays the decode forward as a CUDA graph (upstream ``DecodeCudaGraphRunner``).

Eager decode spends most of its time launching a few hundred small kernels from Python. A CUDA
graph records those launches once; ``replay()`` submits them all with one call. Nothing is
compiled or fused: the same kernels run with the same addresses and shapes, so

* inputs are copied into fixed buffers before the replay, and logits come out in one;
* there is one graph per batch size in ``batch_sizes``; a batch is padded to the next one.
  Padding rows are one-token requests whose KV goes to the reserved slot 0;
* the KV pool must exist before capture and never be reallocated.

Prefill (any length), sampling and scheduling stay outside. See
notes/cuda_graph.md.
"""

from __future__ import annotations

import bisect
import logging
import time

import torch

from zsgl.layers.attention.base_attn_backend import AttentionBackend
from zsgl.layers.logits_processor import LogitsProcessorOutput
from zsgl.model_executor.forward_batch_info import ForwardBatch, ForwardMode

logger = logging.getLogger(__name__)


def get_batch_sizes_to_capture(max_bs: int) -> list[int]:
    """1, 2, 4, then every multiple of 8, and ``max_bs`` itself."""
    sizes = {1, 2, 4, *range(8, max_bs + 1, 8), max_bs}
    return sorted(s for s in sizes if s <= max_bs)


class CudaGraphRunner:
    def __init__(
        self,
        model: torch.nn.Module,
        attn_backend: AttentionBackend,
        req_to_token_pool,
        token_to_kv_pool,
        vocab_size: int,
        device: torch.device,
        max_bs: int,
    ) -> None:
        self.model = model
        self.attn_backend = attn_backend
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool = token_to_kv_pool
        self.device = device
        self.batch_sizes = get_batch_sizes_to_capture(max_bs)
        self.max_bs = self.batch_sizes[-1]
        self.input_ids = torch.zeros(self.max_bs, dtype=torch.int64, device=device)
        self.positions = torch.zeros(self.max_bs, dtype=torch.int64, device=device)
        self.out_cache_loc = torch.zeros(self.max_bs, dtype=torch.int64, device=device)
        # One output buffer for all graphs: a graph's own output tensor would keep
        # bs * vocab * 4 bytes of the shared memory pool alive for every batch size.
        self.logits = torch.zeros(self.max_bs, vocab_size, dtype=torch.float32, device=device)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        attn_backend.init_cuda_graph_state(self.max_bs, req_to_token_pool.max_context_len)
        self._capture_all()

    def _capture_all(self) -> None:
        start = time.perf_counter()
        free_before = torch.cuda.mem_get_info(self.device)[0]
        pool = None
        for bs in reversed(self.batch_sizes):  # largest first, so smaller ones reuse its memory
            self.graphs[bs] = self._capture_one(bs, pool)
            pool = pool or self.graphs[bs].pool()
        used = free_before - torch.cuda.mem_get_info(self.device)[0]
        logger.info(
            "captured %d decode CUDA graphs (bs <= %d) in %.1f s, %.2f GiB",
            len(self.graphs),
            self.max_bs,
            time.perf_counter() - start,
            used / 2**30,
        )

    @torch.inference_mode()
    def _capture_one(self, bs: int, pool) -> torch.cuda.CUDAGraph:
        # every row is a padding row: one token at slot 0
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=bs,
            input_ids=self.input_ids[:bs],
            positions=self.positions[:bs],
            seq_lens=torch.ones(bs, dtype=torch.int64, device=self.device),
            seq_lens_cpu=[1] * bs,
            out_cache_loc=self.out_cache_loc[:bs],
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool=self.token_to_kv_pool,
            attn_backend=self.attn_backend,
        )
        self.attn_backend.init_graph_metadata(fb, bs, num_padding=bs)

        def run() -> None:
            out = self.model(fb.input_ids, fb.positions, fb)
            self.logits[:bs].copy_(out.next_token_logits)

        run()  # lazy initialization (kernel compilation ...) must not happen while recording
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            run()
        return graph

    def can_run(self, fb: ForwardBatch) -> bool:
        return (
            fb.forward_mode.is_decode()
            and fb.token_to_kv_pool is self.token_to_kv_pool
            and not fb.return_full_logits
            and 0 < fb.batch_size <= self.max_bs
        )

    def replay(self, fb: ForwardBatch) -> LogitsProcessorOutput:
        """Same result as the eager forward. The logits are a view of the shared buffer: the
        next replay overwrites them."""
        n = fb.batch_size
        bs = self.batch_sizes[bisect.bisect_left(self.batch_sizes, n)]
        for buf, x in (
            (self.input_ids, fb.input_ids),
            (self.positions, fb.positions),
            (self.out_cache_loc, fb.out_cache_loc),
        ):
            buf[:n].copy_(x)
            buf[n:bs].zero_()
        self.attn_backend.init_graph_metadata(fb, bs, num_padding=bs - n)
        self.graphs[bs].replay()
        return LogitsProcessorOutput(self.logits[:n])
