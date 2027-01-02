"""S8: the Scheduler end to end with the FlashInfer backend (Qwen3-0.6B, bf16).

FlashInfer has no fp32 kernels, and bf16 greedy tokens may flip between near-equal logits. So
instead of comparing tokens with another run, every generated token is checked against the fp32
model: its logit must be (almost) the largest one given the same prefix. Reading a wrong KV slot
gives gaps of several units.
"""

from __future__ import annotations

import pytest
import torch

from tests.utils.hf_reference import DEFAULT_PROMPTS, encode
from zsgl.engine_protocol import GenerateRequest
from zsgl.entrypoints.engine import run_to_completion
from zsgl.layers.attention.torch_native_backend import TorchNativeAttnBackend
from zsgl.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from zsgl.server_args import ServerArgs

pytestmark = [pytest.mark.gpu, pytest.mark.model]

MAX_GAP = 0.3  # measured: 0.13 with flashinfer, 0.13 with torch_native in bf16


@pytest.fixture(scope="module")
def models(qwen3_path):
    from zsgl.configs.model_config import ModelConfig
    from zsgl.model_loader.loader import get_model

    pytest.importorskip("flashinfer")
    cfgs = [ModelConfig.from_pretrained(qwen3_path, d) for d in ("bfloat16", "float32")]
    return [(c, get_model(c, "cuda")) for c in cfgs]


@pytest.fixture(scope="module")
def prompts(qwen3_path):
    long = encode(qwen3_path, [" ".join(f"item {i}," for i in range(400))])[0]
    base = encode(qwen3_path, DEFAULT_PROMPTS)
    return [long, long[:300]] + [base[i % 5] + base[(i + 1) % 5][: i % 7] for i in range(20)]


@torch.inference_mode()
def _max_gap(model, prompt, out) -> float:
    """Largest (best logit - chosen logit) over the generated tokens."""
    ids = prompt + out[:-1]
    fb = ForwardBatch.build(
        ForwardMode.EXTEND,
        ids,
        [len(ids)],
        attn_backend=TorchNativeAttnBackend(),
        device="cuda",
        return_full_logits=True,
    )
    logits = model(fb.input_ids, fb.positions, fb).full_logits[len(prompt) - 1 :]
    chosen = logits.gather(1, torch.tensor(out, device="cuda")[:, None])[:, 0]
    return (logits.max(-1).values - chosen).max().item()


@pytest.mark.parametrize("page_size", [1, 16])
@pytest.mark.parametrize("chunk", [None, 128])
@pytest.mark.parametrize("disable_radix", [True, False], ids=["chunkcache", "radix"])
def test_tokens_are_greedy_under_fp32(models, prompts, qwen3_path, page_size, chunk, disable_radix):
    from zsgl.layers.attention.flashinfer_backend import FlashInferAttnBackend
    from zsgl.managers.scheduler import Scheduler
    from zsgl.model_executor.model_runner import ModelRunner

    (cfg, model), (_, fp32_model) = models
    torch.cuda.empty_cache()  # pools of earlier tests
    sa = ServerArgs(
        model_path=str(qwen3_path),
        page_size=page_size,
        chunked_prefill_size=chunk,
        disable_radix_cache=disable_radix,
        max_total_tokens=16000,
        mem_fraction_static=0.95,
    )
    runner = ModelRunner(cfg, sa, model=model)
    assert isinstance(runner.attn_backend, FlashInferAttnBackend), "auto must pick flashinfer"
    runner.init_memory_pool()
    sched = Scheduler(sa, runner)
    reqs = [
        GenerateRequest(f"r{i}", p, max_new_tokens=32, temperature=0, ignore_eos=True)
        for i, p in enumerate(prompts)
    ]
    out = run_to_completion(sched, reqs)
    sched.check_memory()
    for i, p in enumerate(prompts):
        gap = _max_gap(fp32_model, p, out[f"r{i}"])
        assert gap < MAX_GAP, f"request {i}: {gap}"
