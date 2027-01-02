"""FlashInfer attention backend (S8), checked against the torch_native oracle."""

from __future__ import annotations

import importlib.util
import random
from types import SimpleNamespace

import pytest
import torch

from tests.utils.fake_pools import FakeKVPool, FakeReqToTokenPool
from zsgl.layers.attention.attention_registry import (
    HybridAttnBackend,
    build_attention_backend,
    resolve_backend_name,
)
from zsgl.layers.attention.flashinfer_backend import FlashInferAttnBackend, build_page_table
from zsgl.layers.attention.torch_native_backend import TorchNativeAttnBackend
from zsgl.layers.radix_attention import RadixAttention
from zsgl.model_executor.forward_batch_info import ForwardBatch, ForwardMode

HAS_FLASHINFER = importlib.util.find_spec("flashinfer") is not None
needs_flashinfer = pytest.mark.skipif(not HAS_FLASHINFER, reason="flashinfer is not installed")


def _runner(page_size=1, dtype=torch.bfloat16, device="cuda", heads=(16, 8, 128), **args):
    sa = {"attention_backend": "auto", "prefill_attention_backend": None}
    sa |= {"decode_attention_backend": None} | args
    return SimpleNamespace(
        device=torch.device(device),
        page_size=page_size,
        server_args=SimpleNamespace(**sa),
        model_config=SimpleNamespace(
            num_attention_heads=heads[0],
            num_key_value_heads=heads[1],
            head_dim=heads[2],
            dtype=dtype,
        ),
    )


# ------------------------------------------------------------------------- page table (CPU)


@pytest.mark.parametrize("page_size", [1, 4])
def test_page_table(page_size):
    r2t = FakeReqToTokenPool(3, 32)
    lens, pages = [9, 4, 1], [[7, 2, 5], [3], [6]]
    if page_size == 1:
        pages = [[20, 3, 9, 4, 11, 12, 1, 2, 8], [5, 6, 30, 7], [31]]
    rows = [2, 0, 1]
    for row, n, pg in zip(rows, lens, pages, strict=True):
        r2t.req_to_token[row, :n] = torch.tensor(
            [pg[j // page_size] * page_size + j % page_size for j in range(n)]
        )
    fb = ForwardBatch.build(
        ForwardMode.DECODE, [1, 1, 1], lens, req_pool_indices=rows, req_to_token_pool=r2t
    )
    indices, indptr, last = build_page_table(fb, page_size)
    assert indices.tolist() == [p for pg in pages for p in pg]
    assert indptr.tolist() == ([0, 9, 13, 14] if page_size == 1 else [0, 3, 4, 5])
    assert last.tolist() == ([1, 1, 1] if page_size == 1 else [1, 4, 1])
    assert indices.dtype == indptr.dtype == last.dtype == torch.int32


# ------------------------------------------------------------------------- choosing a backend


def test_auto_falls_back_to_torch_native():
    assert resolve_backend_name("auto", "cpu", torch.bfloat16) == "torch_native"
    assert resolve_backend_name("auto", "cuda", torch.float32) == "torch_native"
    assert resolve_backend_name("torch_native", "cuda", torch.bfloat16) == "torch_native"
    with pytest.raises(KeyError, match="nope"):
        resolve_backend_name("nope", "cuda", torch.bfloat16)


@needs_flashinfer
def test_auto_picks_flashinfer_and_fp32_is_refused():
    assert resolve_backend_name("auto", "cuda", torch.bfloat16) == "flashinfer"
    with pytest.raises(ValueError, match="bfloat16"):
        build_attention_backend(
            _runner(dtype=torch.float32, device="cpu", attention_backend="flashinfer")
        )


def test_hybrid_dispatches_by_phase():
    calls = []

    class Rec(TorchNativeAttnBackend):
        def __init__(self, name):
            self.name = name

        def init_forward_metadata(self, fb):
            calls.append((self.name, "init"))

        def forward_extend(self, *a, **k):
            calls.append((self.name, "extend"))

        def forward_decode(self, *a, **k):
            calls.append((self.name, "decode"))

    be = HybridAttnBackend(Rec("p"), Rec("d"))
    for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
        fb = SimpleNamespace(forward_mode=mode)
        be.init_forward_metadata(fb)
        be.forward(None, None, None, None, fb)
    assert calls == [("p", "init"), ("p", "extend"), ("d", "init"), ("d", "decode")]


# ------------------------------------------------------------------------- kernels vs oracle


@needs_flashinfer
@pytest.mark.gpu
@pytest.mark.parametrize("page_size", [1, 16])
@pytest.mark.parametrize("heads", [(16, 8, 128), (32, 4, 128)], ids=["gqa2", "gqa8"])
@pytest.mark.parametrize("decode", [False, True], ids=["extend", "decode"])
def test_matches_torch_native(page_size, heads, decode):
    """Random lengths, cached prefixes and page placement: as close to the fp32 result as
    torch_native is. (Two bf16 outputs may differ by 1 ulp, which is 0.016 for values in [2, 4),
    so they are not compared with each other.)"""
    h, hkv, d = heads
    rng = random.Random(f"{page_size}-{heads}-{decode}")
    gen = torch.Generator("cuda").manual_seed(0)
    runner = _runner(page_size, heads=heads)
    fi, native = FlashInferAttnBackend(runner), TorchNativeAttnBackend()
    layer = RadixAttention(h, d, d**-0.5, hkv, layer_id=0)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen)

    for bs in (1, 3, 17):
        seq_lens = [rng.randint(2, 600) for _ in range(bs)]
        # prefixes end on a page boundary, as the scheduler guarantees
        prefix = [rng.randrange(0, n) // page_size * page_size for n in seq_lens]
        if decode:
            prefix = [n - 1 for n in seq_lens]
        n_pages = [-(-n // page_size) for n in seq_lens]
        pages = rng.sample(range(1, 2 * sum(n_pages) + 2), sum(n_pages))
        r2t = FakeReqToTokenPool(bs + 2, 640, "cuda")
        rows = rng.sample(range(bs + 2), bs)
        out_loc, at = [], 0
        for row, n, p, np in zip(rows, seq_lens, prefix, n_pages, strict=True):
            pg = pages[at : at + np]
            at += np
            slots = [pg[j // page_size] * page_size + j % page_size for j in range(n)]
            r2t.req_to_token[row, :n] = torch.tensor(slots, device="cuda")
            out_loc += slots[p:]
        num_slots = (max(pages) + 1) * page_size
        cached_k, cached_v = randn(num_slots, hkv, d), randn(num_slots, hkv, d)
        q, k, v = (randn(len(out_loc), x * d) for x in (h, hkv, hkv))
        outs, kvs = [], []
        for be, dtype in (
            (fi, torch.bfloat16),
            (native, torch.bfloat16),
            (native, torch.float32),
        ):
            pool = FakeKVPool(num_slots, hkv, d, 1, dtype, "cuda")
            pool.k_buffer[0].copy_(cached_k)
            pool.v_buffer[0].copy_(cached_v)
            fb = ForwardBatch.build(
                ForwardMode.DECODE if decode else ForwardMode.EXTEND,
                [0] * len(out_loc),
                seq_lens,
                prefix,
                req_pool_indices=rows,
                out_cache_loc=out_loc,
                req_to_token_pool=r2t,
                token_to_kv_pool=pool,
                attn_backend=be,
                device="cuda",
            )
            be.init_forward_metadata(fb)
            outs.append(layer(q.to(dtype), k.to(dtype), v.to(dtype), fb).float())
            kvs.append(torch.stack([pool.k_buffer[0], pool.v_buffer[0]]))
        assert torch.equal(kvs[0], kvs[1]), "both must write the same KV"
        fi_err, native_err = ((o - outs[2]).abs().max().item() for o in outs[:2])
        assert fi_err <= max(1e-2, 1.5 * native_err), (fi_err, native_err)
