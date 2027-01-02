"""Attention backend interface (upstream ``sglang/srt/layers/attention/base_attn_backend.py``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from zsgl.layers.radix_attention import RadixAttention
    from zsgl.model_executor.forward_batch_info import ForwardBatch


class AttentionBackend(ABC):
    # whether decode can be recorded in a CUDA graph (then the two graph methods exist)
    supports_cuda_graph = False

    def init_cuda_graph_state(self, max_bs: int, max_context_len: int) -> None:
        """Allocate the fixed metadata buffers the captured kernels will read."""
        raise NotImplementedError

    def init_graph_metadata(self, forward_batch: ForwardBatch, bs: int, num_padding: int) -> None:
        """``init_forward_metadata`` for the graph of batch size ``bs``, before capture and
        before every replay: fill the fixed buffers; the last ``num_padding`` rows are
        one-token requests at slot 0."""
        raise NotImplementedError

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:  # noqa: B027
        """Precompute per-batch metadata (kernel plans, index tensors). Optional."""

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_decode():
            return self.forward_decode(q, k, v, layer, forward_batch, save_kv_cache)
        return self.forward_extend(q, k, v, layer, forward_batch, save_kv_cache)

    @abstractmethod
    def forward_extend(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor: ...

    @abstractmethod
    def forward_decode(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor: ...
