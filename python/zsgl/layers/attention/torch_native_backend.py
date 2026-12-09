"""Reference attention backend: one ``scaled_dot_product_attention`` call per request.

Upstream: ``sglang/srt/layers/attention/torch_native_backend.py``. Slow but simple; it is
the oracle the faster backends (S8) are checked against.

KV-pool contract used here (the owner's ``MHATokenToKVPool`` provides it):
``set_kv_buffer(layer, loc, k, v)`` with k/v ``[T, num_kv_heads, head_dim]``,
``get_key_buffer(layer_id)`` / ``get_value_buffer(layer_id)`` -> ``[num_slots, num_kv_heads, head_dim]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from zsgl.layers.attention.base_attn_backend import AttentionBackend

if TYPE_CHECKING:
    from zsgl.layers.radix_attention import RadixAttention
    from zsgl.model_executor.forward_batch_info import ForwardBatch


def _sdpa(q, k, v, scale: float, prefix_len: int) -> torch.Tensor:
    """q: [S_q, H, D], k/v: [S_kv, Hkv, D]; query j sits at position prefix_len + j."""
    s_q, s_kv = q.shape[0], k.shape[0]
    q, k, v = (t.transpose(0, 1).unsqueeze(0).contiguous() for t in (q, k, v))
    gqa = q.shape[1] != k.shape[1]
    if s_q == 1:
        out = F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=gqa)
    elif prefix_len == 0:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=gqa)
    else:
        mask = torch.ones(s_q, s_kv, dtype=torch.bool, device=q.device).tril(diagonal=prefix_len)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa)
    return out.squeeze(0).transpose(0, 1)  # [S_q, H, D]


class TorchNativeAttnBackend(AttentionBackend):
    def __init__(self, model_runner=None) -> None:
        del model_runner

    def _save(self, k, v, layer, fb: ForwardBatch, save_kv_cache: bool):
        if save_kv_cache and fb.token_to_kv_pool is not None:
            fb.token_to_kv_pool.set_kv_buffer(layer, fb.out_cache_loc, k, v)

    def _history(self, layer, fb: ForwardBatch, i: int):
        row = fb.req_to_token_pool.req_to_token[fb.req_pool_indices[i], : fb.seq_lens_cpu[i]]
        row = row.to(torch.int64)
        k_buf = fb.token_to_kv_pool.get_key_buffer(layer.layer_id)
        v_buf = fb.token_to_kv_pool.get_value_buffer(layer.layer_id)
        return k_buf[row], v_buf[row]

    def forward_extend(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        fb = forward_batch
        T = q.shape[0]
        q = q.view(T, layer.tp_q_head_num, layer.head_dim)
        k = k.view(T, layer.tp_k_head_num, layer.head_dim)
        v = v.view(T, layer.tp_v_head_num, layer.head_dim)
        self._save(k, v, layer, fb, save_kv_cache)
        out = torch.empty_like(q)
        start = 0
        for i in range(fb.batch_size):
            n = fb.extend_seq_lens_cpu[i]
            prefix = fb.extend_prefix_lens_cpu[i]
            qi = q[start : start + n]
            if fb.token_to_kv_pool is None:
                assert prefix == 0, "no-cache mode cannot attend to a cached prefix"
                ki, vi = k[start : start + n], v[start : start + n]
            else:
                ki, vi = self._history(layer, fb, i)
            out[start : start + n] = _sdpa(
                qi, ki.to(q.dtype), vi.to(q.dtype), layer.scaling, prefix
            )
            start += n
        return out.view(T, -1)

    def forward_decode(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ) -> torch.Tensor:
        fb = forward_batch
        assert fb.token_to_kv_pool is not None, "decode needs a KV pool"
        B = q.shape[0]
        q = q.view(B, layer.tp_q_head_num, layer.head_dim)
        k = k.view(B, layer.tp_k_head_num, layer.head_dim)
        v = v.view(B, layer.tp_v_head_num, layer.head_dim)
        self._save(k, v, layer, fb, save_kv_cache)
        out = torch.empty_like(q)
        for i in range(B):
            ki, vi = self._history(layer, fb, i)
            out[i : i + 1] = _sdpa(
                q[i : i + 1], ki.to(q.dtype), vi.to(q.dtype), layer.scaling, fb.seq_lens_cpu[i] - 1
            )
        return out.view(B, -1)
