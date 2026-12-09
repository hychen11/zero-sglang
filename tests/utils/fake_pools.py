"""Minimal stand-ins for the owner's S5 pools, for testing the model side on its own.

These are deliberately dumb (a dict-free tensor per layer, a plain row table) and are NOT
the S5 implementation: they only satisfy the read/write contract the attention backend uses.
"""

from __future__ import annotations

import torch


class FakeReqToTokenPool:
    def __init__(self, size: int, max_context_len: int, device="cpu") -> None:
        self.size = size
        self.max_context_len = max_context_len
        self.req_to_token = torch.zeros(size, max_context_len, dtype=torch.int64, device=device)


class FakeKVPool:
    def __init__(
        self,
        num_slots: int,
        head_num: int,
        head_dim: int,
        layer_num: int,
        dtype=torch.float32,
        device="cpu",
    ) -> None:
        shape = (num_slots, head_num, head_dim)
        self.k_buffer = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(layer_num)]
        self.v_buffer = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(layer_num)]

    def set_kv_buffer(self, layer, loc, cache_k, cache_v) -> None:
        self.k_buffer[layer.layer_id][loc] = cache_k.to(self.k_buffer[0].dtype)
        self.v_buffer[layer.layer_id][loc] = cache_v.to(self.v_buffer[0].dtype)

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.k_buffer[layer_id]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.v_buffer[layer_id]

    def get_kv_buffer(self, layer_id: int):
        return self.k_buffer[layer_id], self.v_buffer[layer_id]


def cached_generate(
    model,
    cfg,
    prompt: list[int],
    max_new_tokens: int,
    device="cpu",
    slots: list[int] | None = None,
    stop_on_eos: bool = True,
) -> list[int]:
    """Greedy decode through the KV-cache path (prefill + decode) with fake pools.

    ``slots`` optionally gives the KV slot of each position (to test scattered placement).
    """
    from zsgl.layers.attention.torch_native_backend import TorchNativeAttnBackend
    from zsgl.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    total = len(prompt) + max_new_tokens
    slots = slots or list(range(1, total + 1))
    r2t = FakeReqToTokenPool(1, total + 1, device)
    r2t.req_to_token[0, :total] = torch.tensor(slots[:total])
    pool = FakeKVPool(
        max(slots) + 1,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.num_hidden_layers,
        cfg.dtype,
        device,
    )
    be = TorchNativeAttnBackend()
    n = len(prompt)
    fb = ForwardBatch.build(
        ForwardMode.EXTEND,
        prompt,
        [n],
        req_pool_indices=[0],
        out_cache_loc=slots[:n],
        req_to_token_pool=r2t,
        token_to_kv_pool=pool,
        attn_backend=be,
        device=device,
    )
    with torch.inference_mode():
        tok = int(model(fb.input_ids, fb.positions, fb).next_token_logits.argmax(-1)[0])
        out = [tok]
        seq = n
        while len(out) < max_new_tokens and not (stop_on_eos and tok in cfg.eos_token_ids):
            seq += 1
            fb = ForwardBatch.build(
                ForwardMode.DECODE,
                [tok],
                [seq],
                req_pool_indices=[0],
                out_cache_loc=[slots[seq - 1]],
                req_to_token_pool=r2t,
                token_to_kv_pool=pool,
                attn_backend=be,
                device=device,
            )
            tok = int(model(fb.input_ids, fb.positions, fb).next_token_logits.argmax(-1)[0])
            out.append(tok)
    return out


def recompute_generate(
    model, cfg, prompt: list[int], max_new_tokens: int, device="cpu", stop_on_eos: bool = True
) -> list[int]:
    """Greedy decode by recomputing the whole sequence every step (no KV cache)."""
    from zsgl.layers.attention.torch_native_backend import TorchNativeAttnBackend
    from zsgl.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    ids, out = list(prompt), []
    with torch.inference_mode():
        while len(out) < max_new_tokens:
            fb = ForwardBatch.build(
                ForwardMode.EXTEND,
                ids,
                [len(ids)],
                attn_backend=TorchNativeAttnBackend(),
                device=device,
            )
            tok = int(model(fb.input_ids, fb.positions, fb).next_token_logits.argmax(-1)[0])
            out.append(tok)
            ids.append(tok)
            if stop_on_eos and tok in cfg.eos_token_ids:
                break
    return out
