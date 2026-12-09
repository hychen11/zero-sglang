"""The naive (recompute) engine: EngineProtocol behaviour and HF parity."""

from __future__ import annotations

import pytest

from tests.utils.fake_pools import recompute_generate
from tests.utils.tiny_model import tiny_model
from zsgl.engine_protocol import EngineProtocol, GenerateRequest
from zsgl.entrypoints.engine import run_to_completion
from zsgl.managers.naive_engine import NaiveEngine
from zsgl.model_executor.model_runner import ModelRunner
from zsgl.server_args import ServerArgs


@pytest.fixture(scope="module")
def tiny():
    cfg, model = tiny_model(seed=11)
    runner = ModelRunner(cfg, ServerArgs(device="cpu", max_total_tokens=1024), model=model)
    return cfg, model, runner


def test_satisfies_protocol(tiny):
    assert isinstance(NaiveEngine(tiny[2]), EngineProtocol)


def test_greedy_outputs_match_recompute(tiny):
    cfg, model, runner = tiny
    prompts = [[1, 2, 3], [40, 41, 42, 43, 44], [7]]
    reqs = [
        GenerateRequest(f"r{i}", p, max_new_tokens=12, temperature=0, ignore_eos=True)
        for i, p in enumerate(prompts)
    ]
    out = run_to_completion(NaiveEngine(runner), reqs)
    for i, p in enumerate(prompts):
        assert out[f"r{i}"] == recompute_generate(model, cfg, p, 12, stop_on_eos=False)


def test_finish_reasons_and_stop_tokens(tiny):
    cfg, model, runner = tiny
    expected = recompute_generate(model, cfg, [5, 6, 7], 10, stop_on_eos=False)
    stop = expected[3]
    eng = NaiveEngine(runner)
    eng.add_request(
        GenerateRequest(
            "a", [5, 6, 7], max_new_tokens=10, temperature=0, stop_token_ids=[stop], ignore_eos=True
        )
    )
    eng.add_request(
        GenerateRequest("b", [5, 6, 7], max_new_tokens=2, temperature=0, ignore_eos=True)
    )
    seen = {"a": [], "b": []}
    reasons = {}
    while eng.has_unfinished():
        for o in eng.step():
            seen[o.rid].append(o.token_id)
            if o.finished:
                reasons[o.rid] = o.finish_reason
    first_stop = expected.index(stop)
    assert seen["a"] == expected[: first_stop + 1] and reasons["a"] == "stop"
    assert seen["b"] == expected[:2] and reasons["b"] == "length"


def test_abort_and_duplicates(tiny):
    eng = NaiveEngine(tiny[2], max_running_requests=1)
    eng.add_request(GenerateRequest("x", [1, 2], max_new_tokens=50, ignore_eos=True))
    eng.add_request(GenerateRequest("y", [1, 2], max_new_tokens=50, ignore_eos=True))
    with pytest.raises(ValueError):
        eng.add_request(GenerateRequest("x", [3]))
    with pytest.raises(ValueError):
        eng.add_request(GenerateRequest("z", []))
    assert {o.rid for o in eng.step()} == {"x"}  # max_running_requests=1
    eng.abort("x")
    eng.abort("nope")
    assert {o.rid for o in eng.step()} == {"y"}
    eng.abort("y")
    assert not eng.has_unfinished()


@pytest.mark.gpu
@pytest.mark.model
def test_naive_engine_fp32_matches_hf(qwen3_path):
    from tests.utils.hf_reference import DEFAULT_PROMPTS, assert_same_tokens, encode, hf_greedy
    from zsgl.entrypoints.engine import build_engine

    sa = ServerArgs(model_path=str(qwen3_path), dtype="float32", engine="naive")
    eng = build_engine(sa)
    prompts = DEFAULT_PROMPTS[:3]
    ids = encode(qwen3_path, prompts)
    reqs = [
        GenerateRequest(f"p{i}", x, max_new_tokens=24, temperature=0) for i, x in enumerate(ids)
    ]
    out = run_to_completion(eng, reqs)
    ref = hf_greedy(qwen3_path, prompts, max_new_tokens=24, dtype="float32")
    assert_same_tokens([out[f"p{i}"] for i in range(len(prompts))], ref)
