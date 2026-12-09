"""S4 / S6 / S7b red tests on the GPU with Qwen3-0.6B (fp32 so greedy is deterministic).

Run: ``pytest -q tests/managers/test_scheduler_gpu.py --run-owner`` (needs CUDA + the model).
"""

from __future__ import annotations

import pytest

from tests.utils.hf_reference import DEFAULT_PROMPTS, assert_same_tokens, encode, hf_greedy
from zsgl.engine_protocol import GenerateRequest
from zsgl.entrypoints.engine import run_to_completion
from zsgl.server_args import ServerArgs

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.model,
    pytest.mark.sched,
    pytest.mark.kv,
    pytest.mark.glue,
]

RADIX = pytest.mark.radix
CHUNKED = pytest.mark.chunked


@pytest.fixture(scope="module")
def fp32_model(qwen3_path):
    from zsgl.configs.model_config import ModelConfig
    from zsgl.model_loader.loader import get_model

    cfg = ModelConfig.from_pretrained(qwen3_path, "float32")
    return cfg, get_model(cfg, "cuda")


def make(fp32_model, qwen3_path, **kw):
    """A fresh Scheduler (new pools) around the shared fp32 model; counts prefill tokens."""
    import gc

    import torch

    from zsgl.managers.scheduler import Scheduler
    from zsgl.model_executor.model_runner import ModelRunner

    gc.collect()
    torch.cuda.empty_cache()  # pools of earlier tests in this module
    cfg, model = fp32_model
    kw.setdefault("max_total_tokens", 16000)
    kw.setdefault("mem_fraction_static", 0.95)
    kw.setdefault("max_running_requests", 64)
    sa = ServerArgs(model_path=str(qwen3_path), dtype="float32", engine="scheduler", **kw)
    runner = ModelRunner(cfg, sa, model=model)
    runner.init_memory_pool()
    runner.prefill_tokens = 0
    forward = runner.forward

    def counting_forward(fb):
        if fb.forward_mode.is_extend():
            runner.prefill_tokens += fb.num_tokens
        return forward(fb)

    runner.forward = counting_forward
    return Scheduler(sa, runner), runner


def _reqs(prompts_ids, max_new, prefix="q"):
    return [
        GenerateRequest(f"{prefix}{i}", ids, max_new_tokens=max_new, temperature=0)
        for i, ids in enumerate(prompts_ids)
    ]


def _outputs(sched, reqs):
    out = run_to_completion(sched, reqs)
    return [out[r.rid] for r in reqs]


@pytest.mark.parametrize("disable_radix", [True, pytest.param(False, marks=RADIX)])
def test_batch_matches_hf(fp32_model, qwen3_path, disable_radix):
    sched, _ = make(fp32_model, qwen3_path, disable_radix_cache=disable_radix)
    ids = encode(qwen3_path, DEFAULT_PROMPTS)
    ref = hf_greedy(qwen3_path, DEFAULT_PROMPTS, max_new_tokens=48, dtype="float32")
    assert_same_tokens(_outputs(sched, _reqs(ids, 48)), ref)
    sched.check_memory()


@pytest.mark.parametrize("page_size", [1, 16])
def test_32_requests_batched_equal_one_by_one(fp32_model, qwen3_path, page_size):
    """32 prompts of different lengths together give the same tokens as each alone."""
    base = encode(qwen3_path, DEFAULT_PROMPTS)
    prompts = [base[i % 5] + base[(i + 1) % 5][: i % 7] for i in range(32)]
    sched, _ = make(fp32_model, qwen3_path, page_size=page_size, disable_radix_cache=True)
    together = _outputs(sched, _reqs(prompts, 24))
    sched.check_memory()
    for i, p in enumerate(prompts[:8]):
        alone = _outputs(sched, _reqs([p], 24, prefix=f"solo{i}-"))[0]
        assert alone == together[i], f"prompt {i} differs when batched"
    sched.check_memory()


@RADIX
def test_radix_reuses_shared_system_prompt(fp32_model, qwen3_path):
    """64 requests share a ~1k-token system prompt: same outputs with and without the radix
    cache, and >= 90% fewer prefill tokens with it (after one warm-up request)."""
    system = encode(qwen3_path, [" ".join(["The quick brown fox jumps over the lazy dog."] * 100)])[
        0
    ]
    system = system[:1024]
    tails = encode(qwen3_path, [f"Question {i}: what is {i} plus {i}?" for i in range(64)])
    prompts = [system + t for t in tails]
    results = {}
    for disable in (True, False):
        sched, runner = make(
            fp32_model, qwen3_path, disable_radix_cache=disable, max_running_requests=64
        )
        first = _outputs(sched, _reqs(prompts[:1], 8, "w"))
        rest = _outputs(sched, _reqs(prompts[1:], 8, "r"))
        results[disable] = (first + rest, runner.prefill_tokens)
        sched.check_memory()
    (off_out, off_tokens), (on_out, on_tokens) = results[True], results[False]
    assert on_out == off_out
    assert on_tokens <= 0.1 * off_tokens, (on_tokens, off_tokens)


@CHUNKED
@pytest.mark.parametrize("disable_radix", [True, pytest.param(False, marks=RADIX)])
def test_chunk_size_does_not_change_outputs(fp32_model, qwen3_path, disable_radix):
    long = encode(qwen3_path, [" ".join(f"item {i}," for i in range(400))])[0]
    prompts = [long, long[:300], *encode(qwen3_path, DEFAULT_PROMPTS[:3])]
    outs = []
    for chunk in (None, 512, 128):
        sched, _ = make(
            fp32_model, qwen3_path, disable_radix_cache=disable_radix, chunked_prefill_size=chunk
        )
        outs.append(_outputs(sched, _reqs(prompts, 16)))
        sched.check_memory()
    assert outs[0] == outs[1] == outs[2]
