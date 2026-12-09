"""Checkpoint iteration (upstream ``sglang/srt/model_loader/weight_utils.py``)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch


def safetensors_weights_iterator(model_path: str | Path) -> Iterator[tuple[str, torch.Tensor]]:
    from safetensors.torch import safe_open

    files = sorted(Path(model_path).expanduser().glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors under {model_path}")
    for f in files:
        with safe_open(str(f), framework="pt") as st:
            for name in st.keys():  # noqa: SIM118
                yield name, st.get_tensor(name)


def initialize_dummy_weights(
    model: torch.nn.Module, low: float = -1e-2, high: float = 1e-2, seed: int = 1234
) -> None:
    """Small uniform random weights (``--load-format dummy``); norms stay at 1."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for name, p in model.named_parameters():
        if name.endswith("norm.weight") or "layernorm" in name:
            p.data.fill_(1.0)
            continue
        cpu = torch.empty(p.shape, dtype=torch.float32).uniform_(low, high, generator=gen)
        p.data.copy_(cpu.to(p.dtype))
