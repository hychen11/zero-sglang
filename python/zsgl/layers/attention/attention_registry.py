"""Attention backends by name, and how one is chosen (upstream ``attention_registry.py``).

``--attention-backend`` sets both phases; ``--prefill-attention-backend`` /
``--decode-attention-backend`` override one of them. ``auto`` is ``flashinfer`` when it can run
(CUDA, bf16 / fp16, package installed), else ``torch_native``.
"""

from __future__ import annotations

import importlib.util
import logging
from typing import TYPE_CHECKING

from zsgl.layers.attention.base_attn_backend import AttentionBackend
from zsgl.layers.attention.flashinfer_backend import SUPPORTED_DTYPES, FlashInferAttnBackend
from zsgl.layers.attention.torch_native_backend import TorchNativeAttnBackend
from zsgl.utils.registry import Registry

if TYPE_CHECKING:
    from zsgl.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

ATTENTION_BACKENDS: Registry[type] = Registry("attention backend")
ATTENTION_BACKENDS.register("torch_native")(TorchNativeAttnBackend)
ATTENTION_BACKENDS.register("flashinfer")(FlashInferAttnBackend)


class HybridAttnBackend(AttentionBackend):
    """One backend for prefill, another for decode (upstream ``hybrid_attn_backend.py``)."""

    def __init__(self, prefill: AttentionBackend, decode: AttentionBackend) -> None:
        self.prefill = prefill
        self.decode = decode

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        decode = forward_batch.forward_mode.is_decode()
        (self.decode if decode else self.prefill).init_forward_metadata(forward_batch)

    @property
    def supports_cuda_graph(self) -> bool:
        return self.decode.supports_cuda_graph

    def init_cuda_graph_state(self, *args, **kwargs) -> None:
        self.decode.init_cuda_graph_state(*args, **kwargs)

    def init_graph_metadata(self, *args, **kwargs) -> None:
        self.decode.init_graph_metadata(*args, **kwargs)

    def forward_extend(self, *args, **kwargs):
        return self.prefill.forward_extend(*args, **kwargs)

    def forward_decode(self, *args, **kwargs):
        return self.decode.forward_decode(*args, **kwargs)


def resolve_backend_name(name: str, device_type: str, dtype) -> str:
    if name != "auto":
        ATTENTION_BACKENDS.assert_supported([name])
        return name
    if device_type != "cuda" or dtype not in SUPPORTED_DTYPES:
        return "torch_native"
    if importlib.util.find_spec("flashinfer") is None:
        logger.warning("flashinfer is not installed; using the slow torch_native attention")
        return "torch_native"
    return "flashinfer"


def build_attention_backend(model_runner) -> AttentionBackend:
    sa = model_runner.server_args
    prefill, decode = (
        resolve_backend_name(
            name or sa.attention_backend, model_runner.device.type, model_runner.model_config.dtype
        )
        for name in (sa.prefill_attention_backend, sa.decode_attention_backend)
    )
    logger.info("attention backend: prefill=%s decode=%s", prefill, decode)
    if prefill == decode:
        return ATTENTION_BACKENDS[prefill](model_runner)
    return HybridAttnBackend(
        ATTENTION_BACKENDS[prefill](model_runner), ATTENTION_BACKENDS[decode](model_runner)
    )
