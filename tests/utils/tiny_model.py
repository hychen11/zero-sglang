"""A tiny Qwen3 config (and its HF twin) for fast CPU tests."""

from __future__ import annotations

from zsgl.configs.model_config import ModelConfig

TINY = {
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 128,
    "vocab_size": 97,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "max_position_embeddings": 512,
    "tie_word_embeddings": True,
    "hidden_act": "silu",
    "attention_bias": False,
    "torch_dtype": "float32",
}


def tiny_config(dtype: str = "float32", **overrides) -> ModelConfig:
    return ModelConfig.from_dict({**TINY, **overrides}, "tiny", dtype, eos_token_ids=[96])


def tiny_model(dtype: str = "float32", seed: int = 0, **overrides):
    """A zsgl Qwen3 with random (dummy) weights on CPU."""
    from zsgl.model_loader.loader import get_model
    from zsgl.model_loader.weight_utils import initialize_dummy_weights

    cfg = tiny_config(dtype, **overrides)
    model = get_model(cfg, "cpu", load_format="dummy")
    initialize_dummy_weights(model, low=-0.2, high=0.2, seed=seed)
    return cfg, model


def hf_twin(model, cfg: ModelConfig):
    """An HF ``Qwen3ForCausalLM`` holding exactly the zsgl model's weights (needs transformers)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    hf_cfg = Qwen3Config(
        **{k: v for k, v in TINY.items() if k not in ("architectures", "torch_dtype")},
        attn_implementation="sdpa",
    )
    hf = Qwen3ForCausalLM(hf_cfg).to(cfg.dtype).eval()
    sd = dict(checkpoint_weights(model))
    sd["lm_head.weight"] = model.lm_head.weight.data
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all("rotary" in m for m in missing), missing
    return hf


def checkpoint_weights(model):
    """The zsgl model's weights under checkpoint names (unfused q/k/v and gate/up)."""
    cfg = model.config
    for name, p in model.named_parameters():
        if "qkv_proj" in name:
            q, k, v = p.data.split(
                [
                    cfg.num_attention_heads * cfg.head_dim,
                    cfg.num_key_value_heads * cfg.head_dim,
                    cfg.num_key_value_heads * cfg.head_dim,
                ]
            )
            yield name.replace("qkv_proj", "q_proj"), q.clone()
            yield name.replace("qkv_proj", "k_proj"), k.clone()
            yield name.replace("qkv_proj", "v_proj"), v.clone()
        elif "gate_up_proj" in name:
            g, u = p.data.chunk(2)
            yield name.replace("gate_up_proj", "gate_proj"), g.clone()
            yield name.replace("gate_up_proj", "up_proj"), u.clone()
        else:
            yield name, p.data.clone()
