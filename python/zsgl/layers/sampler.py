"""Logits -> next token ids (upstream ``sglang/srt/layers/sampler.py``), torch version.

Greedy rows use ``argmax``; the rest go through temperature -> top-k -> top-p -> sample.
A FlashInfer path can be added later with this one kept as the oracle.
"""

from __future__ import annotations

import torch
from torch import nn

from zsgl.sampling.sampling_batch_info import SamplingBatchInfo


def top_k_top_p_renorm(
    probs: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor
) -> torch.Tensor:
    """Zero out everything outside each row's top-k and top-p nucleus, then renormalize."""
    sorted_p, idx = probs.sort(dim=-1, descending=True)
    ranks = torch.arange(probs.shape[-1], device=probs.device).expand_as(sorted_p)
    sorted_p = sorted_p.masked_fill(ranks >= top_ks.view(-1, 1), 0.0)
    cum = sorted_p.cumsum(dim=-1)
    # keep a token if the mass before it is < top_p (the first token is always kept)
    sorted_p = sorted_p.masked_fill((cum - sorted_p) >= top_ps.view(-1, 1), 0.0)
    out = torch.zeros_like(probs).scatter_(-1, idx, sorted_p)
    return out / out.sum(dim=-1, keepdim=True)


class Sampler(nn.Module):
    def forward(
        self,
        logits: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """``logits``: ``[bs, vocab]`` -> ``[bs]`` int64."""
        greedy = logits.argmax(dim=-1)
        if sampling_info.is_all_greedy:
            return greedy
        probs = torch.softmax(logits.float() / sampling_info.temperatures, dim=-1)
        probs = top_k_top_p_renorm(probs, sampling_info.top_ks, sampling_info.top_ps)
        sampled = torch.multinomial(probs, 1, generator=generator).view(-1)
        return torch.where(sampling_info.top_ks == 1, greedy, sampled)
