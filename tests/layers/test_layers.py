"""S1 layer unit tests (CPU): RMSNorm, RoPE, SiluAndMul, merged linears, embedding."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from zsgl.layers.activation import SiluAndMul
from zsgl.layers.layernorm import RMSNorm
from zsgl.layers.linear import MergedColumnParallelLinear, QKVParallelLinear
from zsgl.layers.rotary_embedding import get_rope
from zsgl.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_matches_formula(dtype):
    torch.manual_seed(0)
    norm = RMSNorm(32, eps=1e-6).to(dtype)
    norm.weight.data = torch.rand(32, dtype=dtype) + 0.5
    x = torch.randn(5, 32, dtype=dtype)
    x32 = x.float()
    ref = norm.weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6)).to(dtype)
    assert torch.equal(norm(x), ref)


def test_rmsnorm_fused_residual():
    torch.manual_seed(0)
    norm = RMSNorm(16)
    x, r = torch.randn(3, 16), torch.randn(3, 16)
    out, new_r = norm(x, r)
    assert torch.equal(new_r, x + r)
    assert torch.allclose(out, norm(x + r))


def test_rmsnorm_matches_hf():
    hf = pytest.importorskip("transformers.models.qwen3.modeling_qwen3")
    torch.manual_seed(0)
    ours, theirs = RMSNorm(64, 1e-6).bfloat16(), hf.Qwen3RMSNorm(64, 1e-6).bfloat16()
    w = torch.rand(64, dtype=torch.bfloat16) + 0.5
    ours.weight.data.copy_(w)
    theirs.weight.data.copy_(w)
    x = torch.randn(7, 64, dtype=torch.bfloat16)
    assert torch.equal(ours(x), theirs(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_matches_hf(dtype):
    hf = pytest.importorskip("transformers.models.qwen3.modeling_qwen3")
    from transformers import Qwen3Config

    head_dim, heads, kv_heads, T = 32, 4, 2, 11
    cfg = Qwen3Config(
        hidden_size=128,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        rope_theta=1e6,
        max_position_embeddings=256,
    )
    hf_rope = hf.Qwen3RotaryEmbedding(cfg)
    rope = get_rope(head_dim, head_dim, 256, 1e6)
    torch.manual_seed(0)
    pos = torch.tensor([0, 1, 2, 3, 7, 8, 100, 101, 150, 254, 255])
    q = torch.randn(T, heads * head_dim, dtype=dtype)
    k = torch.randn(T, kv_heads * head_dim, dtype=dtype)
    oq, ok = rope(pos, q, k)
    qh = q.view(1, T, heads, head_dim).transpose(1, 2)
    kh = k.view(1, T, kv_heads, head_dim).transpose(1, 2)
    cos, sin = hf_rope(qh, pos.view(1, -1))
    rq, rk = hf.apply_rotary_pos_emb(qh, kh, cos, sin)
    assert torch.equal(oq, rq.transpose(1, 2).reshape(T, -1))
    assert torch.equal(ok, rk.transpose(1, 2).reshape(T, -1))


def test_rope_position_zero_is_identity_and_norm_preserving():
    rope = get_rope(16, 16, 64, 10000.0)
    q, k = torch.randn(3, 32), torch.randn(3, 16)
    oq, ok = rope(torch.tensor([0, 5, 63]), q, k)
    assert torch.allclose(oq[0], q[0]) and torch.allclose(ok[0], k[0])
    assert torch.allclose(oq.view(3, 2, 16).norm(dim=-1), q.view(3, 2, 16).norm(dim=-1), atol=1e-5)


def test_silu_and_mul():
    x = torch.randn(4, 10)
    assert torch.allclose(SiluAndMul()(x), F.silu(x[:, :5]) * x[:, 5:])


def test_qkv_linear_loads_shards():
    torch.manual_seed(0)
    layer = QKVParallelLinear(8, head_size=4, total_num_heads=4, total_num_kv_heads=2)
    q, k, v = torch.randn(16, 8), torch.randn(8, 8), torch.randn(8, 8)
    for shard, w in (("q", q), ("k", k), ("v", v)):
        layer.weight.weight_loader(layer.weight, w, shard)
    x = torch.randn(3, 8)
    out, bias = layer(x)
    assert bias is None
    assert torch.allclose(out, torch.cat([x @ q.t(), x @ k.t(), x @ v.t()], dim=-1))


def test_merged_column_linear_loads_shards():
    layer = MergedColumnParallelLinear(6, [5, 5])
    g, u = torch.randn(5, 6), torch.randn(5, 6)
    layer.weight.weight_loader(layer.weight, g, 0)
    layer.weight.weight_loader(layer.weight, u, 1)
    x = torch.randn(2, 6)
    assert torch.allclose(layer(x)[0], torch.cat([x @ g.t(), x @ u.t()], dim=-1))


def test_tied_lm_head_shares_storage():
    emb = VocabParallelEmbedding(10, 4)
    head = ParallelLMHead(10, 4).tie_weights(emb)
    emb.weight.data.fill_(3.0)
    assert head.weight.data_ptr() == emb.weight.data_ptr()
    assert torch.equal(emb(torch.tensor([1, 2])), torch.full((2, 4), 3.0))
