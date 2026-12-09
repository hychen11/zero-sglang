"""Model configuration parsed from a Hugging Face checkpoint directory.

Mirrors the fields of upstream ``sglang/srt/configs/model_config.py::ModelConfig`` that a
dense decoder-only model needs. Parsed straight from ``config.json`` (and
``generation_config.json`` for EOS ids) so ``transformers`` is not a runtime dependency.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
}


def resolve_dtype(dtype: str | torch.dtype, default: torch.dtype = torch.bfloat16) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype == "auto":
        return default
    try:
        return _DTYPES[dtype]
    except KeyError:
        raise ValueError(f"unknown dtype {dtype!r}; choose from {sorted(_DTYPES)}") from None


def _as_list(x) -> list[int]:
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [int(x)]


@dataclass
class ModelConfig:
    model_path: str
    architectures: list[str]
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    hidden_act: str = "silu"
    attention_bias: bool = False
    dtype: torch.dtype = torch.bfloat16
    eos_token_ids: list[int] = field(default_factory=list)

    @property
    def context_len(self) -> int:
        return self.max_position_embeddings

    @classmethod
    def from_dict(
        cls,
        cfg: dict,
        model_path: str = "",
        dtype: str | torch.dtype = "auto",
        eos_token_ids: list[int] | None = None,
    ) -> ModelConfig:
        heads = cfg["num_attention_heads"]
        head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
        eos = eos_token_ids if eos_token_ids is not None else _as_list(cfg.get("eos_token_id"))
        return cls(
            model_path=model_path,
            architectures=list(cfg.get("architectures") or []),
            hidden_size=cfg["hidden_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=heads,
            num_key_value_heads=cfg.get("num_key_value_heads", heads),
            head_dim=head_dim,
            intermediate_size=cfg["intermediate_size"],
            vocab_size=cfg["vocab_size"],
            rms_norm_eps=cfg.get("rms_norm_eps", 1e-6),
            rope_theta=float(cfg.get("rope_theta", 10000.0)),
            max_position_embeddings=cfg.get("max_position_embeddings", 4096),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            hidden_act=cfg.get("hidden_act", "silu"),
            attention_bias=bool(cfg.get("attention_bias", False)),
            dtype=resolve_dtype(dtype, resolve_dtype(cfg.get("torch_dtype", "bfloat16"))),
            eos_token_ids=eos,
        )

    @classmethod
    def from_pretrained(
        cls, model_path: str | Path, dtype: str | torch.dtype = "auto"
    ) -> ModelConfig:
        path = Path(model_path).expanduser()
        cfg = json.loads((path / "config.json").read_text())
        eos = _as_list(cfg.get("eos_token_id"))
        gen = path / "generation_config.json"
        if gen.is_file():
            for t in _as_list(json.loads(gen.read_text()).get("eos_token_id")):
                if t not in eos:
                    eos.append(t)
        return cls.from_dict(cfg, str(path), dtype, eos)
