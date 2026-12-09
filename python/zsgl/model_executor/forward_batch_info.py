"""What one model forward needs (upstream ``sglang/srt/model_executor/forward_batch_info.py``).

``ScheduleBatch`` (scheduler side, CPU-oriented, owner's S4 code) is turned into a
``ForwardBatch`` (model side, device tensors) by ``ForwardBatch.init_new``. Everything the
attention backend reads about KV placement is here:

- ``req_pool_indices[i]``: row of request ``i`` in ``req_to_token_pool.req_to_token``
- ``seq_lens[i]``: total tokens of request ``i`` after this forward (prefix + new)
- ``out_cache_loc[t]``: KV slot where new token ``t`` is written
- ``extend_prefix_lens[i]`` / ``extend_seq_lens[i]``: cached prefix / new tokens (EXTEND)

With ``token_to_kv_pool is None`` the batch runs in "no cache" mode: plain causal
attention over the new tokens only (prefix must be 0). The naive engine uses it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, auto
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from zsgl.layers.attention.base_attn_backend import AttentionBackend
    from zsgl.managers.schedule_batch import ScheduleBatch
    from zsgl.model_executor.model_runner import ModelRunner
    from zsgl.sampling.sampling_batch_info import SamplingBatchInfo


class ForwardMode(IntEnum):
    EXTEND = auto()  # prefill, possibly on top of a cached prefix or as one chunk
    DECODE = auto()  # one new token per request
    IDLE = auto()

    def is_extend(self) -> bool:
        return self == ForwardMode.EXTEND

    def is_decode(self) -> bool:
        return self == ForwardMode.DECODE

    def is_idle(self) -> bool:
        return self == ForwardMode.IDLE


def _long(x, device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.int64)
    return torch.tensor(list(x), dtype=torch.int64, device=device)


@dataclass
class ForwardBatch:
    forward_mode: ForwardMode
    batch_size: int
    input_ids: torch.Tensor  # [num_tokens]
    positions: torch.Tensor  # [num_tokens]
    seq_lens: torch.Tensor  # [batch_size]
    seq_lens_cpu: list[int]
    req_pool_indices: torch.Tensor | None = None  # [batch_size]
    out_cache_loc: torch.Tensor | None = None  # [num_tokens]
    extend_prefix_lens: torch.Tensor | None = None
    extend_seq_lens: torch.Tensor | None = None
    extend_prefix_lens_cpu: list[int] | None = None
    extend_seq_lens_cpu: list[int] | None = None
    req_to_token_pool: Any = None  # has .req_to_token [rows, max_context_len]
    token_to_kv_pool: Any = None  # get_key_buffer / get_value_buffer / set_kv_buffer
    attn_backend: AttentionBackend | None = None
    sampling_info: SamplingBatchInfo | None = None
    return_full_logits: bool = False

    @property
    def num_tokens(self) -> int:
        return int(self.input_ids.shape[0])

    @classmethod
    def build(
        cls,
        forward_mode: ForwardMode,
        input_ids,
        seq_lens: list[int],
        prefix_lens: list[int] | None = None,
        req_pool_indices=None,
        out_cache_loc=None,
        req_to_token_pool=None,
        token_to_kv_pool=None,
        attn_backend=None,
        sampling_info=None,
        device: str | torch.device = "cpu",
        return_full_logits: bool = False,
    ) -> ForwardBatch:
        """Build from plain lists. For DECODE, ``seq_lens`` include the new token."""
        seq_lens = [int(s) for s in seq_lens]
        bs = len(seq_lens)
        if forward_mode.is_decode():
            prefix_lens = [s - 1 for s in seq_lens]
        prefix_lens = [int(p) for p in (prefix_lens or [0] * bs)]
        extend_lens = [s - p for s, p in zip(seq_lens, prefix_lens, strict=True)]
        positions = (
            torch.cat(
                [
                    torch.arange(p, s, dtype=torch.int64)
                    for p, s in zip(prefix_lens, seq_lens, strict=True)
                ]
            )
            if bs
            else torch.empty(0, dtype=torch.int64)
        )
        input_ids = _long(input_ids, device)
        assert input_ids.shape[0] == sum(extend_lens), (input_ids.shape, extend_lens)
        return cls(
            forward_mode=forward_mode,
            batch_size=bs,
            input_ids=input_ids,
            positions=positions.to(device),
            seq_lens=_long(seq_lens, device),
            seq_lens_cpu=seq_lens,
            req_pool_indices=None if req_pool_indices is None else _long(req_pool_indices, device),
            out_cache_loc=None if out_cache_loc is None else _long(out_cache_loc, device),
            extend_prefix_lens=_long(prefix_lens, device),
            extend_seq_lens=_long(extend_lens, device),
            extend_prefix_lens_cpu=prefix_lens,
            extend_seq_lens_cpu=extend_lens,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool=token_to_kv_pool,
            attn_backend=attn_backend,
            sampling_info=sampling_info,
            return_full_logits=return_full_logits,
        )

    @classmethod
    def init_new(cls, batch: ScheduleBatch, model_runner: ModelRunner) -> ForwardBatch:
        """Model-side view of a prepared ``ScheduleBatch``.

        Reads (filled by the owner's ``prepare_for_extend`` / ``prepare_for_decode``):
        ``forward_mode``, ``input_ids``, ``req_pool_indices``, ``seq_lens``,
        ``out_cache_loc``, ``prefix_lens`` and ``sampling_info``.
        """
        if batch.forward_mode.is_decode():
            prefix_lens = None
        else:
            prefix_lens = list(batch.prefix_lens)
        fb = cls.build(
            batch.forward_mode,
            batch.input_ids,
            [int(s) for s in batch.seq_lens],
            prefix_lens,
            req_pool_indices=batch.req_pool_indices,
            out_cache_loc=batch.out_cache_loc,
            req_to_token_pool=model_runner.req_to_token_pool,
            token_to_kv_pool=model_runner.token_to_kv_pool,
            attn_backend=model_runner.attn_backend,
            sampling_info=batch.sampling_info,
            device=model_runner.device,
        )
        if model_runner.attn_backend is not None:
            model_runner.attn_backend.init_forward_metadata(fb)
        return fb
