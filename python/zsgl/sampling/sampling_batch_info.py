"""Batched sampling parameters (upstream ``sglang/srt/sampling/sampling_batch_info.py``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from zsgl.sampling.sampling_params import SamplingParams


@dataclass
class SamplingBatchInfo:
    temperatures: torch.Tensor  # [bs, 1] float32
    top_ps: torch.Tensor  # [bs] float32
    top_ks: torch.Tensor  # [bs] int64
    is_all_greedy: bool

    @classmethod
    def from_params(
        cls, params: Sequence[SamplingParams], vocab_size: int, device: str | torch.device = "cpu"
    ) -> SamplingBatchInfo:
        temps = torch.tensor([p.temperature for p in params], dtype=torch.float32, device=device)
        return cls(
            temperatures=temps.view(-1, 1),
            top_ps=torch.tensor([p.top_p for p in params], dtype=torch.float32, device=device),
            top_ks=torch.tensor(
                [min(p.top_k, vocab_size) for p in params], dtype=torch.int64, device=device
            ),
            is_all_greedy=all(p.is_greedy for p in params),
        )

    @classmethod
    def from_schedule_batch(cls, batch, vocab_size: int, device="cpu") -> SamplingBatchInfo:
        return cls.from_params([r.sampling_params for r in batch.reqs], vocab_size, device)
