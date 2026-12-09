"""HF ``architectures`` name -> model class."""

from __future__ import annotations

from zsgl.utils.registry import Registry

MODEL_REGISTRY: Registry[type] = Registry("model architecture")


def get_model_class(architectures: list[str]) -> type:
    import zsgl.models.qwen3  # noqa: F401  (registers itself)

    for arch in architectures:
        if arch in MODEL_REGISTRY:
            return MODEL_REGISTRY[arch]
    raise ValueError(f"unsupported architectures {architectures}; known: {MODEL_REGISTRY.names()}")
