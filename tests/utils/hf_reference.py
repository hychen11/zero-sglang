"""HF-parity harness: reference outputs from Hugging Face ``transformers``.

Every model-correctness test (S1 forward, S2 KV cache, S4 batching, S7b radix on/off,
S8 attention backends, S12 TP) compares zsgl against these functions:

    ref = hf_greedy(model_path, prompts, max_new_tokens=64)
    assert_same_tokens(zsgl_outputs, ref)

Models are cached per (path, dtype, device) for the whole test session. Prompts are
token-id lists or strings; strings are encoded with the model's tokenizer without a
chat template, so zsgl tests must feed the same ids.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

DEFAULT_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Explain the difference between a process and a thread.",
    "1, 1, 2, 3, 5, 8,",
    "大语言模型推理中的 KV Cache 是",
]


@dataclass
class HFGreedyResult:
    prompt_ids: list[list[int]]
    output_ids: list[list[int]]  # generated tokens only, EOS kept if produced


def _dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    return {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[dtype]


@functools.lru_cache(maxsize=2)
def load_hf(model_path: str, dtype: str = "bfloat16", device: str = "cuda"):
    """Load (and cache) an HF causal LM + tokenizer in eval mode."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=_dtype(dtype))
    return model.to(device).eval(), _tokenizer(model_path)


@functools.lru_cache(maxsize=4)
def _tokenizer(model_path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path)


def encode(model_path: str | Path, prompts: Sequence[str | list[int]]) -> list[list[int]]:
    """Token ids for each prompt (lists pass through unchanged)."""
    tok = _tokenizer(str(model_path))
    return [p if isinstance(p, list) else tok.encode(p, add_special_tokens=False) for p in prompts]


@torch.inference_mode()
def hf_greedy(
    model_path: str | Path,
    prompts: Sequence[str | list[int]] = DEFAULT_PROMPTS,
    max_new_tokens: int = 64,
    dtype: str = "bfloat16",
    device: str = "cuda",
) -> HFGreedyResult:
    """Greedy-decode each prompt separately (no padding effects) with HF ``generate``."""
    model, tok = load_hf(str(model_path), dtype, device)
    prompt_ids = encode(model_path, prompts)
    outputs = []
    for ids in prompt_ids:
        inp = torch.tensor([ids], device=device)
        out = model.generate(
            inp,
            attention_mask=torch.ones_like(inp),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        )
        outputs.append(out[0, len(ids) :].tolist())
    return HFGreedyResult(prompt_ids, outputs)


@torch.inference_mode()
def hf_logits(
    model_path: str | Path,
    input_ids: list[int],
    dtype: str = "bfloat16",
    device: str = "cuda",
) -> torch.Tensor:
    """Full-sequence logits ``[seq_len, vocab]`` (float32, on CPU) for one prompt."""
    model, _ = load_hf(str(model_path), dtype, device)
    out = model(torch.tensor([input_ids], device=device))
    return out.logits[0].float().cpu()


def assert_same_tokens(actual: Sequence[Sequence[int]], expected: HFGreedyResult) -> None:
    """Exact token match per prompt, with a readable first-divergence message."""
    assert len(actual) == len(expected.output_ids), "different number of outputs"
    for i, (a, e) in enumerate(zip(actual, expected.output_ids, strict=True)):
        a = list(a)
        if a != e:
            j = next(
                (k for k, (x, y) in enumerate(zip(a, e, strict=False)) if x != y),
                min(len(a), len(e)),
            )
            raise AssertionError(
                f"prompt {i}: first divergence at generated token {j}: "
                f"got {a[j : j + 5]}, HF {e[j : j + 5]} (lengths {len(a)} vs {len(e)})"
            )


def assert_close_logits(actual: torch.Tensor, expected: torch.Tensor, atol: float) -> None:
    diff = (actual.float().cpu() - expected.float().cpu()).abs().max().item()
    assert diff < atol, f"max |logits diff| = {diff:.4g} >= {atol}"
