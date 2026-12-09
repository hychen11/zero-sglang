"""Torch-native attention backend (CPU): cached paths must equal plain causal attention."""

from __future__ import annotations

import torch

from tests.utils.fake_pools import FakeKVPool, FakeReqToTokenPool
from zsgl.layers.attention.torch_native_backend import TorchNativeAttnBackend
from zsgl.layers.radix_attention import RadixAttention
from zsgl.model_executor.forward_batch_info import ForwardBatch, ForwardMode

H, HKV, D = 4, 2, 8


def _layer():
    return RadixAttention(H, D, D**-0.5, HKV, layer_id=0)


def _qkv(T, seed):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(T, H * D, generator=g),
        torch.randn(T, HKV * D, generator=g),
        torch.randn(T, HKV * D, generator=g),
    )


def _reference(q, k, v):
    """Plain causal GQA attention over one sequence."""
    T = q.shape[0]
    qh = q.view(T, H, D).transpose(0, 1)
    kh = k.view(T, HKV, D).transpose(0, 1).repeat_interleave(H // HKV, 0)
    vh = v.view(T, HKV, D).transpose(0, 1).repeat_interleave(H // HKV, 0)
    s = (qh @ kh.transpose(1, 2)) * D**-0.5
    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    return (s.softmax(-1) @ vh).transpose(0, 1).reshape(T, H * D)


def test_no_cache_extend_is_causal_attention():
    q, k, v = _qkv(9, 0)
    fb = ForwardBatch.build(
        ForwardMode.EXTEND, list(range(9)), [9], attn_backend=TorchNativeAttnBackend()
    )
    out = _layer()(q, k, v, fb)
    assert torch.allclose(out, _reference(q, k, v), atol=1e-5)


def test_extend_on_cached_prefix_then_decode_matches_full_attention():
    """Prefill 5 tokens, extend 4 more on top of the cached prefix, then decode 3 one by one,
    with KV slots scattered across the pool; every output equals full causal attention."""
    T = 12
    q, k, v = _qkv(T, 1)
    ref = _reference(q, k, v)
    slots = torch.randperm(40)[:T] + 1
    r2t, pool = FakeReqToTokenPool(4, 64), FakeKVPool(64, HKV, D, 1)
    r2t.req_to_token[2, :T] = slots
    be, layer = TorchNativeAttnBackend(), _layer()

    def run(mode, a, b):
        fb = ForwardBatch.build(
            mode,
            list(range(b - a)),
            [b],
            prefix_lens=[a],
            req_pool_indices=[2],
            out_cache_loc=slots[a:b],
            req_to_token_pool=r2t,
            token_to_kv_pool=pool,
            attn_backend=be,
        )
        return layer(q[a:b], k[a:b], v[a:b], fb)

    assert torch.allclose(run(ForwardMode.EXTEND, 0, 5), ref[0:5], atol=1e-5)
    assert torch.allclose(run(ForwardMode.EXTEND, 5, 9), ref[5:9], atol=1e-5)
    for t in range(9, T):
        assert torch.allclose(run(ForwardMode.DECODE, t, t + 1), ref[t : t + 1], atol=1e-5)
    # the new K/V were written where out_cache_loc said
    assert torch.equal(pool.k_buffer[0][slots], k.view(T, HKV, D))


def test_batched_requests_do_not_see_each_other():
    (qa, ka, va), (qb, kb, vb) = _qkv(6, 2), _qkv(4, 3)
    r2t, pool = FakeReqToTokenPool(4, 16), FakeKVPool(32, HKV, D, 1)
    r2t.req_to_token[0, :6] = torch.arange(1, 7)
    r2t.req_to_token[3, :4] = torch.arange(20, 24)
    fb = ForwardBatch.build(
        ForwardMode.EXTEND,
        list(range(10)),
        [6, 4],
        req_pool_indices=[0, 3],
        out_cache_loc=list(range(1, 7)) + list(range(20, 24)),
        req_to_token_pool=r2t,
        token_to_kv_pool=pool,
        attn_backend=TorchNativeAttnBackend(),
    )
    out = _layer()(torch.cat([qa, qb]), torch.cat([ka, kb]), torch.cat([va, vb]), fb)
    assert torch.allclose(out[:6], _reference(qa, ka, va), atol=1e-5)
    assert torch.allclose(out[6:], _reference(qb, kb, vb), atol=1e-5)


def test_forward_batch_positions_and_lengths():
    fb = ForwardBatch.build(ForwardMode.EXTEND, list(range(7)), [5, 6], prefix_lens=[2, 2])
    assert fb.positions.tolist() == [2, 3, 4, 2, 3, 4, 5]
    assert fb.extend_seq_lens_cpu == [3, 4] and fb.num_tokens == 7
    fb = ForwardBatch.build(ForwardMode.DECODE, [1, 2], [8, 3])
    assert fb.positions.tolist() == [7, 2] and fb.extend_prefix_lens_cpu == [7, 2]
