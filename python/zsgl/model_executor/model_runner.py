"""Runs the model for a ForwardBatch (upstream ``sglang/srt/model_executor/model_runner.py``).

🤖 agent-written: model loading, memory profiling, attention backend, ``forward`` / ``sample``.
``init_memory_pool`` only sizes and constructs the owner's S5 classes (``ReqToTokenPool``,
``MHATokenToKVPool``, ``TokenToKVPoolAllocator`` / ``PagedTokenToKVPoolAllocator``).
"""

from __future__ import annotations

import logging

import torch

from zsgl.configs.model_config import ModelConfig
from zsgl.layers.attention.attention_registry import build_attention_backend
from zsgl.layers.logits_processor import LogitsProcessorOutput
from zsgl.layers.sampler import Sampler
from zsgl.mem_cache.memory_pool import kv_bytes_per_token
from zsgl.model_executor.cuda_graph_runner import CudaGraphRunner
from zsgl.model_executor.forward_batch_info import ForwardBatch
from zsgl.server_args import ServerArgs

logger = logging.getLogger(__name__)


def compute_max_total_num_tokens(
    total_bytes: int,
    free_bytes: int,
    mem_fraction_static: float,
    cell_size: int,
    page_size: int = 1,
    max_total_tokens: int | None = None,
) -> int:
    """KV token capacity, the way upstream ``ModelRunner.profile_max_num_token`` does it.

    ``mem_fraction_static`` is the fraction of the *whole* GPU that weights + KV may use,
    so the KV pool gets ``free - total * (1 - mem_fraction_static)`` bytes (measured after
    the weights are loaded). Rounded down to a page multiple, capped by ``max_total_tokens``.
    """
    rest = free_bytes - total_bytes * (1.0 - mem_fraction_static)
    tokens = max(0, int(rest // cell_size))
    if max_total_tokens is not None:
        tokens = min(tokens, max_total_tokens)
    tokens = tokens // page_size * page_size
    if tokens <= 0:
        raise RuntimeError(
            f"not enough memory for the KV cache (free={free_bytes / 2**30:.2f} GiB, "
            f"mem_fraction_static={mem_fraction_static}); raise --mem-fraction-static"
        )
    return tokens


class ModelRunner:
    def __init__(
        self,
        model_config: ModelConfig,
        server_args: ServerArgs,
        model: torch.nn.Module | None = None,
    ) -> None:
        self.model_config = model_config
        self.server_args = server_args
        self.device = torch.device(server_args.device)
        self.page_size = server_args.page_size
        torch.manual_seed(server_args.random_seed)
        if model is None:
            from zsgl.model_loader.loader import get_model

            model = get_model(model_config, self.device, server_args.load_format)
        self.model = model
        self.sampler = Sampler()
        self.attn_backend = build_attention_backend(self)
        self.req_to_token_pool = None
        self.token_to_kv_pool = None
        self.token_to_kv_pool_allocator = None
        self.max_total_num_tokens = 0
        self.graph_runner: CudaGraphRunner | None = None

    # ------------------------------------------------------------------ memory

    @property
    def cell_size(self) -> int:
        c = self.model_config
        return kv_bytes_per_token(c.num_key_value_heads, c.head_dim, c.num_hidden_layers, c.dtype)

    def profile_max_num_token(self) -> int:
        sa = self.server_args
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self.device)
            return compute_max_total_num_tokens(
                total,
                free,
                sa.mem_fraction_static,
                self.cell_size,
                self.page_size,
                sa.max_total_tokens,
            )
        if sa.max_total_tokens is None:
            raise ValueError("--max-total-tokens is required on CPU")
        return sa.max_total_tokens // self.page_size * self.page_size

    def init_memory_pool(self) -> None:
        """Size the KV pool from free memory and build the owner's pools / allocator."""
        from zsgl.mem_cache.allocator import PagedTokenToKVPoolAllocator, TokenToKVPoolAllocator
        from zsgl.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool

        sa, c = self.server_args, self.model_config
        self.max_total_num_tokens = self.profile_max_num_token()
        context_len = min(sa.context_length or c.context_len, c.context_len)
        self.req_to_token_pool = ReqToTokenPool(sa.max_running_requests, context_len, self.device)
        self.token_to_kv_pool = MHATokenToKVPool(
            self.max_total_num_tokens,
            self.page_size,
            c.dtype,
            c.num_key_value_heads,
            c.head_dim,
            c.num_hidden_layers,
            self.device,
        )
        if self.page_size == 1:
            self.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
                self.max_total_num_tokens, self.device, self.token_to_kv_pool
            )
        else:
            self.token_to_kv_pool_allocator = PagedTokenToKVPoolAllocator(
                self.max_total_num_tokens, self.page_size, self.device, self.token_to_kv_pool
            )
        logger.info(
            "KV cache: %d tokens (%.2f GiB), page_size=%d, req rows=%d, context=%d",
            self.max_total_num_tokens,
            self.max_total_num_tokens * self.cell_size / 2**30,
            self.page_size,
            sa.max_running_requests,
            context_len,
        )
        self.init_cuda_graphs()

    def init_cuda_graphs(self) -> None:
        """Capture the decode graphs (S9); they record the KV pool's addresses, so after it."""
        sa = self.server_args
        if (
            sa.disable_decode_cuda_graph
            or self.device.type != "cuda"
            or not self.attn_backend.supports_cuda_graph
        ):
            return
        self.graph_runner = CudaGraphRunner(
            self.model,
            self.attn_backend,
            self.req_to_token_pool,
            self.token_to_kv_pool,
            self.model_config.vocab_size,
            self.device,
            min(sa.cuda_graph_max_bs or 256, sa.max_running_requests),
        )

    # ------------------------------------------------------------------ forward

    @torch.inference_mode()
    def forward(self, forward_batch: ForwardBatch) -> LogitsProcessorOutput:
        if self.graph_runner is not None and self.graph_runner.can_run(forward_batch):
            return self.graph_runner.replay(forward_batch)
        self.attn_backend.init_forward_metadata(forward_batch)
        return self.model(forward_batch.input_ids, forward_batch.positions, forward_batch)

    @torch.inference_mode()
    def sample(
        self, logits_output: LogitsProcessorOutput, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        info = forward_batch.sampling_info
        assert info is not None, "ForwardBatch.sampling_info is required for sampling"
        return self.sampler(logits_output.next_token_logits, info)
