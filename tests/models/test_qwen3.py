"""S1/S2 model correctness.

CPU (tiny random Qwen3): logits equal HF's ``Qwen3ForCausalLM`` with the same weights, the
checkpoint loader round-trips, and KV-cache decoding equals full recomputation.

GPU + local model (Qwen3-0.6B): bf16 logits equal HF; greedy generation through the
KV-cache path and through the naive engine equals HF ``generate``. Exact token equality is
checked in fp32: in bf16 our fused qkv / gate_up GEMMs pick different cuBLAS kernels than
HF's separate projections for single-token decode, so long greedy runs may legitimately
drift (prefill logits still match bit for bit).
"""

from __future__ import annotations

import pytest
import torch

from tests.utils.fake_pools import cached_generate, recompute_generate
from tests.utils.tiny_model import checkpoint_weights, hf_twin, tiny_config, tiny_model
from zsgl.layers.attention.torch_native_backend import TorchNativeAttnBackend
from zsgl.model_executor.forward_batch_info import ForwardBatch, ForwardMode


def _full_logits(model, ids, device="cpu"):
    fb = ForwardBatch.build(
        ForwardMode.EXTEND,
        ids,
        [len(ids)],
        attn_backend=TorchNativeAttnBackend(),
        device=device,
        return_full_logits=True,
    )
    return model(fb.input_ids, fb.positions, fb)


# ----------------------------------------------------------------------------- CPU, tiny


def test_tiny_logits_match_hf():
    pytest.importorskip("transformers")
    cfg, model = tiny_model()
    hf = hf_twin(model, cfg)
    ids = [5, 17, 3, 88, 42, 9, 61]
    out = _full_logits(model, ids)
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0]
    assert torch.allclose(out.full_logits, ref, atol=1e-5)
    assert torch.allclose(out.next_token_logits[0], ref[-1], atol=1e-5)


def test_load_weights_roundtrip():
    cfg, model = tiny_model(seed=3)
    from zsgl.models.qwen3 import Qwen3ForCausalLM

    fresh = Qwen3ForCausalLM(cfg)
    fresh.load_weights(checkpoint_weights(model))
    for (n, a), (_, b) in zip(model.named_parameters(), fresh.named_parameters(), strict=True):
        assert torch.equal(a, b), n


def test_load_weights_reports_missing():
    cfg, model = tiny_model()
    from zsgl.models.qwen3 import Qwen3ForCausalLM

    weights = [(n, w) for n, w in checkpoint_weights(model) if "down_proj" not in n]
    with pytest.raises(ValueError, match="missing"):
        Qwen3ForCausalLM(cfg).load_weights(weights)


def test_batched_extend_equals_separate():
    cfg, model = tiny_model()
    a, b = [1, 2, 3, 4, 5], [9, 8, 7]
    fb = ForwardBatch.build(
        ForwardMode.EXTEND, a + b, [5, 3], attn_backend=TorchNativeAttnBackend()
    )
    both = model(fb.input_ids, fb.positions, fb).next_token_logits
    assert torch.allclose(both[0], _full_logits(model, a).next_token_logits[0], atol=1e-5)
    assert torch.allclose(both[1], _full_logits(model, b).next_token_logits[0], atol=1e-5)


@pytest.mark.parametrize("scatter", [False, True])
def test_kv_cache_decode_equals_recompute(scatter):
    cfg, model = tiny_model(seed=7)
    prompt = [3, 14, 15, 92, 65, 35]
    slots = (torch.randperm(200)[:40] + 1).tolist() if scatter else None
    cached = cached_generate(model, cfg, prompt, 30, slots=slots, stop_on_eos=False)
    assert cached == recompute_generate(model, cfg, prompt, 30, stop_on_eos=False)


def test_model_config_from_pretrained(tmp_path):
    import json

    from tests.utils.tiny_model import TINY
    from zsgl.configs.model_config import ModelConfig

    (tmp_path / "config.json").write_text(json.dumps({**TINY, "eos_token_id": 5}))
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [5, 7]}))
    cfg = ModelConfig.from_pretrained(tmp_path, "bfloat16")
    assert cfg.eos_token_ids == [5, 7] and cfg.dtype == torch.bfloat16
    assert cfg.head_dim == 16 and cfg.num_key_value_heads == 2 and cfg.tie_word_embeddings
    assert tiny_config().dtype == torch.float32


# ----------------------------------------------------------------------------- GPU, real model


@pytest.fixture(scope="module")
def qwen3_bf16(qwen3_path):
    from zsgl.configs.model_config import ModelConfig
    from zsgl.model_loader.loader import get_model

    cfg = ModelConfig.from_pretrained(qwen3_path, "bfloat16")
    return cfg, get_model(cfg, "cuda")


@pytest.fixture(scope="module")
def qwen3_fp32(qwen3_path):
    from zsgl.configs.model_config import ModelConfig
    from zsgl.model_loader.loader import get_model

    cfg = ModelConfig.from_pretrained(qwen3_path, "float32")
    return cfg, get_model(cfg, "cuda")


@pytest.mark.gpu
@pytest.mark.model
def test_bf16_prefill_logits_match_hf(qwen3_path, qwen3_bf16):
    from tests.utils.hf_reference import DEFAULT_PROMPTS, assert_close_logits, encode, hf_logits

    _, model = qwen3_bf16
    for ids in encode(qwen3_path, DEFAULT_PROMPTS):
        out = _full_logits(model, ids, "cuda").full_logits
        assert_close_logits(out, hf_logits(qwen3_path, ids), atol=2e-2)


@pytest.mark.gpu
@pytest.mark.model
def test_fp32_prefill_logits_match_hf(qwen3_path, qwen3_fp32):
    from tests.utils.hf_reference import assert_close_logits, encode, hf_logits

    _, model = qwen3_fp32
    ids = encode(qwen3_path, ["The capital of France is"])[0]
    out = _full_logits(model, ids, "cuda").full_logits
    assert_close_logits(out, hf_logits(qwen3_path, ids, dtype="float32"), atol=1e-3)


@pytest.mark.gpu
@pytest.mark.model
def test_fp32_kv_cache_generate_matches_hf(qwen3_path, qwen3_fp32):
    from tests.utils.hf_reference import DEFAULT_PROMPTS, assert_same_tokens, encode, hf_greedy

    cfg, model = qwen3_fp32
    ref = hf_greedy(qwen3_path, DEFAULT_PROMPTS, max_new_tokens=64, dtype="float32")
    ours = [
        cached_generate(model, cfg, ids, 64, device="cuda")
        for ids in encode(qwen3_path, DEFAULT_PROMPTS)
    ]
    assert_same_tokens(ours, ref)


@pytest.mark.gpu
@pytest.mark.model
def test_bf16_kv_cache_decode_close_to_hf(qwen3_path, qwen3_bf16):
    """bf16, teacher-forced on HF's greedy tokens: every decode step's logits stay within 1.0 of
    HF's and HF's choice is in our top-5 (exact equality is not expected, see module docstring)."""
    from tests.utils.fake_pools import FakeKVPool, FakeReqToTokenPool
    from tests.utils.hf_reference import DEFAULT_PROMPTS, encode, hf_greedy, load_hf

    cfg, model = qwen3_bf16
    hf_model, _ = load_hf(str(qwen3_path))
    ref = hf_greedy(qwen3_path, DEFAULT_PROMPTS, max_new_tokens=32)
    be = TorchNativeAttnBackend()
    for ids, gen in zip(encode(qwen3_path, DEFAULT_PROMPTS), ref.output_ids, strict=True):
        full = ids + gen
        with torch.inference_mode():
            hf_logits = hf_model(torch.tensor([full], device="cuda")).logits[0].float()
        r2t = FakeReqToTokenPool(1, len(full) + 1, "cuda")
        r2t.req_to_token[0, : len(full)] = torch.arange(1, len(full) + 1)
        pool = FakeKVPool(
            len(full) + 1,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.num_hidden_layers,
            cfg.dtype,
            "cuda",
        )
        n = len(ids)
        fb = ForwardBatch.build(
            ForwardMode.EXTEND,
            ids,
            [n],
            req_pool_indices=[0],
            out_cache_loc=list(range(1, n + 1)),
            req_to_token_pool=r2t,
            token_to_kv_pool=pool,
            attn_backend=be,
            device="cuda",
        )
        logits = [model(fb.input_ids, fb.positions, fb).next_token_logits[0]]
        for L in range(n + 1, len(full)):
            fb = ForwardBatch.build(
                ForwardMode.DECODE,
                [full[L - 1]],
                [L],
                req_pool_indices=[0],
                out_cache_loc=[L],
                req_to_token_pool=r2t,
                token_to_kv_pool=pool,
                attn_backend=be,
                device="cuda",
            )
            logits.append(model(fb.input_ids, fb.positions, fb).next_token_logits[0])
        for step, ours in enumerate(logits):
            theirs = hf_logits[n - 1 + step]
            assert (ours - theirs).abs().max().item() < 1.0, step
            assert gen[step] in ours.topk(5).indices.tolist(), step
