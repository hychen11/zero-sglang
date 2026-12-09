"""S5 red tests: ReqToTokenPool and MHATokenToKVPool (owner: python/zsgl/mem_cache/memory_pool.py).

Run: ``pytest -q tests/mem_cache/test_memory_pool.py --run-kv``
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from zsgl.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool

pytestmark = pytest.mark.kv


# ----------------------------------------------------------------------------- ReqToTokenPool


def test_req_to_token_shape_and_dtype():
    pool = ReqToTokenPool(size=4, max_context_len=32)
    assert pool.size == 4 and pool.max_context_len == 32
    assert pool.req_to_token.shape == (4, 32)
    assert pool.req_to_token.dtype == torch.int64
    assert pool.available_size() == 4


def test_req_rows_are_distinct_and_reusable():
    pool = ReqToTokenPool(4, 8)
    a = pool.alloc(1)
    b = pool.alloc(2)
    rows = a + b
    assert len(rows) == 3 and len(set(rows)) == 3
    assert all(0 <= r < 4 for r in rows)
    assert pool.available_size() == 1
    pool.free(a[0])
    assert pool.available_size() == 2
    pool.free(b)
    assert pool.available_size() == 4
    again = pool.alloc(4)
    assert sorted(again) == [0, 1, 2, 3]


def test_req_alloc_is_all_or_nothing():
    pool = ReqToTokenPool(2, 8)
    assert pool.alloc(3) is None
    assert pool.available_size() == 2
    pool.alloc(2)
    assert pool.alloc(1) is None


def test_req_write_and_clear():
    pool = ReqToTokenPool(3, 8)
    (row,) = pool.alloc(1)
    pool.write((row, slice(2, 5)), torch.tensor([7, 8, 9]))
    assert pool.req_to_token[row, 2:5].tolist() == [7, 8, 9]
    view = pool.req_to_token[row]
    pool.write((row, slice(0, 1)), torch.tensor([4]))
    assert view[0].item() == 4, "rows handed out as views must see later writes"
    pool.clear()
    assert pool.available_size() == 3


# ----------------------------------------------------------------------------- MHATokenToKVPool


def _layer(i):
    return SimpleNamespace(layer_id=i)


@pytest.mark.parametrize("page_size", [1, 4])
def test_kv_buffers_shape_includes_padding_page(page_size):
    pool = MHATokenToKVPool(
        size=32, page_size=page_size, dtype=torch.float32, head_num=2, head_dim=4, layer_num=3
    )
    assert len(pool.k_buffer) == 3 and len(pool.v_buffer) == 3
    for buf in pool.k_buffer + pool.v_buffer:
        assert buf.shape == (32 + page_size, 2, 4)
        assert buf.dtype == torch.float32
    assert pool.get_kv_size_bytes() == 2 * 3 * (32 + page_size) * 2 * 4 * 4


def test_kv_set_and_get_per_layer():
    pool = MHATokenToKVPool(16, 1, torch.float32, 2, 4, 2)
    loc = torch.tensor([3, 9, 1])
    k, v = torch.randn(3, 2, 4), torch.randn(3, 2, 4)
    pool.set_kv_buffer(_layer(1), loc, k, v)
    assert torch.equal(pool.get_key_buffer(1)[loc], k)
    assert torch.equal(pool.get_value_buffer(1)[loc], v)
    kb, vb = pool.get_kv_buffer(1)
    assert torch.equal(kb[loc], k) and torch.equal(vb[loc], v)
    assert pool.get_key_buffer(0).abs().sum() == 0, "other layers untouched"


def test_kv_set_casts_to_pool_dtype():
    pool = MHATokenToKVPool(8, 1, torch.bfloat16, 1, 2, 1)
    k = torch.tensor([[[1.5, -2.0]]], dtype=torch.float32)
    pool.set_kv_buffer(_layer(0), torch.tensor([2]), k, k)
    assert pool.get_key_buffer(0).dtype == torch.bfloat16
    assert pool.get_key_buffer(0)[2].float().tolist() == [[1.5, -2.0]]


def test_kv_pool_works_with_attention_backend():
    """The owner's pool plugs into the agent's attention backend (same contract as the fakes)."""
    from tests.utils.fake_pools import FakeReqToTokenPool
    from zsgl.layers.attention.torch_native_backend import TorchNativeAttnBackend
    from zsgl.layers.radix_attention import RadixAttention
    from zsgl.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    H, D, T = 2, 4, 5
    pool = MHATokenToKVPool(16, 1, torch.float32, H, D, 1)
    r2t = FakeReqToTokenPool(1, 8)
    r2t.req_to_token[0, :T] = torch.tensor([5, 2, 9, 11, 3])
    layer = RadixAttention(H, D, D**-0.5, H, 0)
    q, k, v = torch.randn(T, H * D), torch.randn(T, H * D), torch.randn(T, H * D)
    be = TorchNativeAttnBackend()
    cached = ForwardBatch.build(
        ForwardMode.EXTEND,
        list(range(T)),
        [T],
        req_pool_indices=[0],
        out_cache_loc=[5, 2, 9, 11, 3],
        req_to_token_pool=r2t,
        token_to_kv_pool=pool,
        attn_backend=be,
    )
    plain = ForwardBatch.build(ForwardMode.EXTEND, list(range(T)), [T], attn_backend=be)
    assert torch.allclose(layer(q, k, v, cached), layer(q, k, v, plain), atol=1e-6)
