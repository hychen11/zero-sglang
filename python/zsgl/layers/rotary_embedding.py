"""Rotary position embedding, neox (rotate-half) style.

Upstream: ``sglang/srt/layers/rotary_embedding/base.py::RotaryEmbedding`` and ``get_rope``.
cos/sin are cached in float32 and cast to the activation dtype before use, which is what
HF does, so bf16 outputs match HF bit for bit.
"""

from __future__ import annotations

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool = True,
    ) -> None:
        super().__init__()
        if not is_neox_style:
            raise NotImplementedError("only neox-style rotary embedding is implemented")
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (
            base ** (torch.arange(0, rotary_dim, 2, dtype=torch.int64).float() / rotary_dim)
        )
        t = torch.arange(max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [max_pos, rotary_dim / 2]
        self.register_buffer("cos_cache", freqs.cos(), persistent=False)
        self.register_buffer("sin_cache", freqs.sin(), persistent=False)

    def _apply(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [T, H, head_size]; cos/sin: [T, 1, rotary_dim/2] in x.dtype
        rot, rest = x[..., : self.rotary_dim], x[..., self.rotary_dim :]
        half = self.rotary_dim // 2
        x1, x2 = rot[..., :half], rot[..., half:]
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
        out = rot * cos + torch.cat([-x2, x1], dim=-1) * sin
        return torch.cat([out, rest], dim=-1) if rest.numel() else out

    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``query``: ``[T, num_heads * head_size]``, ``key``: ``[T, num_kv_heads * head_size]``."""
        T = positions.shape[0]
        cos = self.cos_cache[positions].to(query.dtype).unsqueeze(1)
        sin = self.sin_cache[positions].to(query.dtype).unsqueeze(1)
        q = self._apply(query.view(T, -1, self.head_size), cos, sin)
        k = self._apply(key.view(T, -1, self.head_size), cos, sin)
        return q.reshape(query.shape), k.reshape(key.shape)


def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    is_neox_style: bool = True,
    rope_scaling: dict | None = None,
) -> RotaryEmbedding:
    if rope_scaling:
        raise NotImplementedError(f"rope_scaling {rope_scaling} is not supported yet")
    return RotaryEmbedding(head_size, rotary_dim, max_position, base, is_neox_style)
