"""Build a model and load its weights (upstream ``sglang/srt/model_loader/loader.py``)."""

from __future__ import annotations

import torch

from zsgl.configs.model_config import ModelConfig
from zsgl.model_loader.weight_utils import initialize_dummy_weights, safetensors_weights_iterator
from zsgl.models.registry import get_model_class


def get_model(
    model_config: ModelConfig, device: str | torch.device = "cuda", load_format: str = "auto"
) -> torch.nn.Module:
    cls = get_model_class(model_config.architectures)
    old = torch.get_default_dtype()
    torch.set_default_dtype(model_config.dtype)
    try:
        with torch.device(device):
            model = cls(model_config)
    finally:
        torch.set_default_dtype(old)
    if load_format == "dummy":
        initialize_dummy_weights(model)
    elif load_format in ("auto", "safetensors"):
        model.load_weights(
            (n, w.to(model_config.dtype))
            for n, w in safetensors_weights_iterator(model_config.model_path)
        )
    else:
        raise ValueError(f"unknown load_format {load_format!r}")
    return model.eval()
