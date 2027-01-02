"""S4 / S6 / S7b red tests: the batching Scheduler end to end on CPU.

Owner code under test: ``managers/scheduler.py`` (the owner methods), ``schedule_batch.py``
(``Req.init_next_round_input``, ``prepare_for_*``, ``filter_batch``, ``merge_batch``),
``schedule_policy.py``, ``mem_cache/common.py``, plus the S5 pools and (radix variants)
the S7a tree. The model is ``tests/utils/dummy_runner.py``: outputs are a function of the
sequence read back from the KV slots, so any KV mix-up changes the tokens.

Run, as the pieces land::

    pytest -q tests/managers --run-sched --run-kv --run-glue            # ChunkCache variants
    pytest -q tests/managers --run-owner                                 # + radix + chunked
"""

from __future__ import annotations

import random

import pytest

from tests.utils.dummy_runner import make_scheduler, reference_generate
from zsgl.engine_protocol import EngineProtocol, GenerateRequest

VOCAB = 1000
EOS = (0,)

BASE = [pytest.mark.sched, pytest.mark.kv, pytest.mark.glue]
CHUNK = pytest.param(True, marks=BASE, id="chunkcache")
RADIX = pytest.param(False, marks=[*BASE, pytest.mark.radix], id="radix")
CACHES = [CHUNK, RADIX]


def greq(rid, prompt, max_new=8, **kw) -> GenerateRequest:
    kw.setdefault("temperature", 0.0)
    return GenerateRequest(rid=rid, input_ids=list(prompt), max_new_tokens=max_new, **kw)


def expected(r: GenerateRequest):
    return reference_generate(
        r.input_ids, r.max_new_tokens, VOCAB, EOS, r.ignore_eos, r.stop_token_ids
    )


def drive(sched, arrivals=None, aborts=None, max_steps=5000):
    """Run until idle. ``arrivals`` / ``aborts``: {step: [GenerateRequest] / [rid]} applied
    before that step. Returns (tokens per rid, finish reason per rid, per-step outputs)."""
    arrivals, aborts = dict(arrivals or {}), dict(aborts or {})
    toks: dict[str, list[int]] = {}
    reasons: dict[str, str] = {}
    per_step = []
    step = 0
    while step < max_steps:
        for r in arrivals.pop(step, []):
            toks.setdefault(r.rid, [])
            sched.add_request(r)
        for rid in aborts.pop(step, []):
            sched.abort(rid)
        if not sched.has_unfinished() and not arrivals and not aborts:
            break
        outs = sched.step()
        per_step.append(outs)
        for o in outs:
            assert o.rid not in reasons, f"{o.rid} produced output after finishing"
            toks.setdefault(o.rid, []).append(o.token_id)
            if o.finished:
                reasons[o.rid] = o.finish_reason
        step += 1
    assert step < max_steps, "scheduler did not finish (livelock?)"
    return toks, reasons, per_step


def assert_all_correct(reqs, toks, reasons):
    for r in reqs:
        exp, why = expected(r)
        assert toks[r.rid] == exp, f"{r.rid}: wrong tokens"
        assert reasons[r.rid] == why, f"{r.rid}: finish reason {reasons[r.rid]} != {why}"


# ----------------------------------------------------------------------------- basics


@pytest.mark.parametrize("disable_radix", CACHES)
def test_satisfies_engine_protocol(disable_radix):
    sched, _ = make_scheduler(disable_radix_cache=disable_radix)
    assert isinstance(sched, EngineProtocol)
    assert not sched.has_unfinished()


@pytest.mark.parametrize("disable_radix", CACHES)
def test_single_request(disable_radix):
    sched, runner = make_scheduler(disable_radix_cache=disable_radix)
    r = greq("a", [5, 6, 7, 8], max_new=6, ignore_eos=True)
    toks, reasons, per_step = drive(sched, {0: [r]})
    assert_all_correct([r], toks, reasons)
    assert len(per_step) == 6, "one prefill step + 5 decode steps"
    assert [f.mode for f in runner.forward_log] == ["extend"] + ["decode"] * 5
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CACHES)
def test_batch_of_requests(disable_radix):
    sched, runner = make_scheduler(disable_radix_cache=disable_radix)
    rng = random.Random(0)
    reqs = [
        greq(
            f"r{i}",
            [rng.randrange(1, VOCAB) for _ in range(rng.randint(1, 40))],
            max_new=rng.randint(1, 20),
            ignore_eos=True,
        )
        for i in range(12)
    ]
    toks, reasons, _ = drive(sched, {0: reqs})
    assert_all_correct(reqs, toks, reasons)
    assert runner.forward_log[0].mode == "extend" and runner.forward_log[0].batch_size == 12
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CACHES)
def test_finish_reasons(disable_radix):
    sched, _ = make_scheduler(disable_radix_cache=disable_radix)
    probe = greq("p", [3, 1, 4, 1, 5], max_new=30, ignore_eos=True)
    stop = expected(probe)[0][4]
    reqs = [
        greq("len", [3, 1, 4, 1, 5], max_new=3, ignore_eos=True),
        greq("stop", [3, 1, 4, 1, 5], max_new=30, ignore_eos=True, stop_token_ids=[stop]),
        greq("one", [9], max_new=1),
    ]
    toks, reasons, _ = drive(sched, {0: reqs})
    assert_all_correct(reqs, toks, reasons)
    assert reasons["len"] == "length" and reasons["stop"] == "stop"
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CACHES)
def test_eos_finishes_unless_ignored(disable_radix):
    """Find a prompt whose dummy output hits EOS early; it stops there unless ignore_eos."""
    sched, _ = make_scheduler(disable_radix_cache=disable_radix, eos_token_ids=(0,))
    prompt = next(
        [i, j]
        for i in range(1, 400)
        for j in range(1, 50)
        if 0 in reference_generate([i, j], 40, VOCAB, ignore_eos=True)[0][:40]
    )
    a = greq("eos", prompt, max_new=40)
    b = greq("noeos", prompt, max_new=40, ignore_eos=True)
    toks, reasons, _ = drive(sched, {0: [a, b]})
    assert_all_correct([a, b], toks, reasons)
    assert reasons["eos"] == "stop" and toks["eos"][-1] == 0
    assert len(toks["noeos"]) == 40
    sched.check_memory()


# ----------------------------------------------------------------------------- continuous batching


@pytest.mark.parametrize("disable_radix", CACHES)
def test_new_request_joins_running_batch(disable_radix):
    """A request arriving mid-run is prefilled on the very next step (prefill first) and then
    decodes in the same batch as the old one."""
    sched, runner = make_scheduler(disable_radix_cache=disable_radix)
    a = greq("a", [1, 2, 3], max_new=10, ignore_eos=True)
    b = greq("b", [7, 7, 7, 7], max_new=4, ignore_eos=True)
    toks, reasons, per_step = drive(sched, {0: [a], 3: [b]})
    assert_all_correct([a, b], toks, reasons)
    modes = [f.mode for f in runner.forward_log]
    assert modes[:5] == ["extend", "decode", "decode", "extend", "decode"]
    assert runner.forward_log[3].batch_size == 1, "only the new request is prefilled"
    assert runner.forward_log[4].batch_size == 2, "then both decode together"
    assert {o.rid for o in per_step[3]} == {"b"}
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CACHES)
def test_finished_requests_leave_the_batch(disable_radix):
    sched, runner = make_scheduler(disable_radix_cache=disable_radix)
    reqs = [greq(f"r{n}", [n, n + 1], max_new=n, ignore_eos=True) for n in (2, 4, 6)]
    toks, reasons, per_step = drive(sched, {0: reqs})
    assert_all_correct(reqs, toks, reasons)
    decode_sizes = [f.batch_size for f in runner.forward_log if f.mode == "decode"]
    assert decode_sizes == [3, 2, 2, 1, 1]
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CACHES)
def test_max_running_requests(disable_radix):
    sched, runner = make_scheduler(disable_radix_cache=disable_radix, max_running_requests=3)
    reqs = [greq(f"r{i}", [i + 1] * (i + 2), max_new=5, ignore_eos=True) for i in range(8)]
    toks, reasons, _ = drive(sched, {0: reqs})
    assert_all_correct(reqs, toks, reasons)
    running = set()
    for f in runner.forward_log:
        assert f.batch_size <= 3
        running |= set(f.req_pool_indices)
    assert max(running) < 3, "only req_to_token rows 0..2 exist"
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CACHES)
def test_max_prefill_tokens_splits_admission(disable_radix):
    """Without chunking, each prefill step admits requests until max_prefill_tokens is used."""
    sched, runner = make_scheduler(disable_radix_cache=disable_radix, max_prefill_tokens=20)
    reqs = [greq(f"r{i}", [i + 1] * 8, max_new=3, ignore_eos=True) for i in range(6)]
    toks, reasons, _ = drive(sched, {0: reqs})
    assert_all_correct(reqs, toks, reasons)
    extends = [f for f in runner.forward_log if f.mode == "extend"]
    assert len(extends) >= 3
    for f in extends:
        assert sum(f.extend_lens) <= 20 or f.batch_size == 1
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CACHES)
@pytest.mark.parametrize("page_size", [1, 4, 16])
def test_tight_kv_memory(disable_radix, page_size):
    """KV for only ~2 requests at a time: admission waits for memory, never over-commits, and
    every request still completes correctly (no retraction needed)."""
    sched, _ = make_scheduler(
        disable_radix_cache=disable_radix, page_size=page_size, max_total_tokens=96
    )
    rng = random.Random(page_size)
    reqs = [
        greq(
            f"r{i}",
            [rng.randrange(1, VOCAB) for _ in range(rng.randint(10, 30))],
            max_new=rng.randint(5, 15),
            ignore_eos=True,
        )
        for i in range(10)
    ]
    toks, reasons, _ = drive(sched, {0: reqs})
    assert_all_correct(reqs, toks, reasons)
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CACHES)
@pytest.mark.parametrize("page_size", [4, 16])
def test_page_sizes(disable_radix, page_size):
    sched, _ = make_scheduler(disable_radix_cache=disable_radix, page_size=page_size)
    reqs = [
        greq(f"r{i}", list(range(1, 2 + 3 * i)), max_new=2 * i + 1, ignore_eos=True)
        for i in range(10)
    ]
    toks, reasons, _ = drive(sched, {0: reqs[:5], 4: reqs[5:]})
    assert_all_correct(reqs, toks, reasons)
    sched.check_memory()


# ----------------------------------------------------------------------------- abort


@pytest.mark.parametrize("disable_radix", CACHES)
def test_abort_waiting_and_running(disable_radix):
    sched, _ = make_scheduler(disable_radix_cache=disable_radix, max_running_requests=1)
    a = greq("a", [1, 2, 3], max_new=20, ignore_eos=True)
    b = greq("b", [4, 5, 6], max_new=20, ignore_eos=True)  # waits: only one row
    c = greq("c", [7, 8], max_new=4, ignore_eos=True)
    toks, reasons, _ = drive(sched, {0: [a, b, c]}, aborts={3: ["a", "b", "unknown"]})
    assert toks["a"] == expected(a)[0][:3], "a produced 3 tokens, then stopped"
    assert toks["b"] == [] and "a" not in reasons and "b" not in reasons
    assert_all_correct([c], toks, reasons)
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CACHES)
def test_duplicate_and_empty_requests_rejected(disable_radix):
    sched, _ = make_scheduler(disable_radix_cache=disable_radix)
    sched.add_request(greq("x", [1]))
    with pytest.raises(ValueError):
        sched.add_request(greq("x", [2]))
    with pytest.raises(ValueError):
        sched.add_request(greq("y", []))


@pytest.mark.parametrize("disable_radix", CACHES)
@pytest.mark.parametrize("page_size", [1, 4])
def test_request_larger_than_kv_pool_rejected(disable_radix, page_size):
    """A request that can never fit is rejected at once instead of blocking the queue; one
    that fills the pool exactly still runs."""
    sched, _ = make_scheduler(
        disable_radix_cache=disable_radix, page_size=page_size, max_total_tokens=64
    )
    with pytest.raises(ValueError, match="KV slots"):
        sched.add_request(greq("prompt", range(1, 101), max_new=1, ignore_eos=True))
    with pytest.raises(ValueError, match="KV slots"):
        sched.add_request(greq("output", range(1, 51), max_new=16, ignore_eos=True))
    assert not sched.has_unfinished()
    fits = greq("fits", range(1, 51), max_new=15, ignore_eos=True)  # 50 + 15 - 1 == 64
    small = greq("small", [7, 8, 9], max_new=4, ignore_eos=True)
    toks, reasons, _ = drive(sched, {0: [fits, small]}, max_steps=200)
    assert_all_correct([fits, small], toks, reasons)
    sched.check_memory()


# ----------------------------------------------------------------------------- radix cache (S7b)


@pytest.mark.parametrize("page_size", [1, 4])
@pytest.mark.sched
@pytest.mark.kv
@pytest.mark.glue
@pytest.mark.radix
def test_shared_prefix_is_reused(page_size):
    sched, runner = make_scheduler(disable_radix_cache=False, page_size=page_size)
    system = list(range(100, 164))  # 64 shared tokens
    a = greq("a", system + [1, 2, 3], max_new=5, ignore_eos=True)
    b = greq("b", system + [9, 9], max_new=5, ignore_eos=True)
    toks, reasons, _ = drive(sched, {0: [a]})
    n_log = len(runner.forward_log)
    toks2, reasons2, _ = drive(sched, {0: [b]})
    assert_all_correct([a], toks, reasons)
    assert_all_correct([b], toks2, reasons2)
    ext = runner.forward_log[n_log]
    assert ext.mode == "extend" and ext.prefix_lens[0] >= 64, ext
    assert sched.tree_cache.total_size() > 0
    sched.check_memory()


@pytest.mark.sched
@pytest.mark.kv
@pytest.mark.glue
@pytest.mark.radix
def test_finished_output_is_cached_for_multi_turn():
    """Turn 2 = turn 1's prompt + answer + new text: almost everything is a cache hit."""
    sched, runner = make_scheduler(disable_radix_cache=False)
    t1 = greq("t1", list(range(1, 41)), max_new=10, ignore_eos=True)
    toks, _, _ = drive(sched, {0: [t1]})
    t2 = greq("t2", t1.input_ids + toks["t1"] + [7, 7, 7], max_new=3, ignore_eos=True)
    n_log = len(runner.forward_log)
    toks2, reasons2, _ = drive(sched, {0: [t2]})
    assert_all_correct([t2], toks2, reasons2)
    assert runner.forward_log[n_log].prefix_lens[0] >= 40 + 9
    sched.check_memory()


@pytest.mark.parametrize("page_size", [1, 4])
@pytest.mark.sched
@pytest.mark.kv
@pytest.mark.glue
@pytest.mark.radix
def test_radix_evicts_under_memory_pressure(page_size):
    """Many distinct prompts through a small pool: the tree fills up and must evict to admit
    new requests; outputs stay correct and nothing leaks."""
    sched, _ = make_scheduler(disable_radix_cache=False, page_size=page_size, max_total_tokens=128)
    rng = random.Random(1)
    reqs = [
        greq(f"r{i}", [rng.randrange(1, VOCAB) for _ in range(30)], max_new=8, ignore_eos=True)
        for i in range(20)
    ]
    toks, reasons, _ = drive(sched, {i * 3: [r] for i, r in enumerate(reqs)})
    assert_all_correct(reqs, toks, reasons)
    sched.check_memory()


@pytest.mark.sched
@pytest.mark.kv
@pytest.mark.glue
@pytest.mark.radix
def test_concurrent_requests_sharing_a_prefix():
    """Requests sharing a prefix run at the same time; locks keep the shared nodes alive."""
    sched, _ = make_scheduler(disable_radix_cache=False, max_total_tokens=256)
    system = list(range(200, 232))
    first = greq("warm", system, max_new=2, ignore_eos=True)
    rest = [
        greq(f"r{i}", system + [i + 1] * (i + 1), max_new=10, ignore_eos=True) for i in range(6)
    ]
    toks, reasons, _ = drive(sched, {0: [first], 3: rest[:3], 5: rest[3:]})
    assert_all_correct([first, *rest], toks, reasons)
    sched.check_memory()


# ----------------------------------------------------------------------------- chunked prefill (S6)


def _chunk_param(disable_radix):
    marks = [*BASE, pytest.mark.chunked] + ([] if disable_radix else [pytest.mark.radix])
    return pytest.param(disable_radix, marks=marks, id="chunkcache" if disable_radix else "radix")


CHUNKED = [_chunk_param(True), _chunk_param(False)]


@pytest.mark.parametrize("disable_radix", CHUNKED)
def test_long_prompt_is_prefilled_in_chunks(disable_radix):
    sched, runner = make_scheduler(disable_radix_cache=disable_radix, chunked_prefill_size=8)
    r = greq("long", list(range(1, 31)), max_new=4, ignore_eos=True)  # 30 tokens -> 8+8+8+6
    toks, reasons, per_step = drive(sched, {0: [r]})
    assert_all_correct([r], toks, reasons)
    extends = [f for f in runner.forward_log if f.mode == "extend"]
    assert [f.extend_lens[0] for f in extends] == [8, 8, 8, 6]
    assert [f.prefix_lens[0] for f in extends] == [0, 8, 16, 24]
    assert per_step[0] == per_step[1] == per_step[2] == [], "no output before the last chunk"
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CHUNKED)
@pytest.mark.parametrize("chunk", [4, 16, 64])
def test_chunked_prefill_with_concurrent_decodes(disable_radix, chunk):
    """Chunk size never changes the outputs, and no prefill step computes more than ``chunk``
    new tokens (short prompts that do not fit are chunked too)."""
    sched, runner = make_scheduler(disable_radix_cache=disable_radix, chunked_prefill_size=chunk)
    rng = random.Random(chunk)
    short = [
        greq(f"s{i}", [rng.randrange(1, VOCAB) for _ in range(5)], max_new=30, ignore_eos=True)
        for i in range(3)
    ]
    long = [
        greq(f"l{i}", [rng.randrange(1, VOCAB) for _ in range(150)], max_new=5, ignore_eos=True)
        for i in range(2)
    ]
    toks, reasons, _ = drive(sched, {0: short, 2: long})
    assert_all_correct(short + long, toks, reasons)
    for f in runner.forward_log:
        if f.mode == "extend":
            assert sum(f.extend_lens) <= chunk
    sched.check_memory()


@pytest.mark.parametrize("disable_radix", CHUNKED)
def test_abort_chunked_request(disable_radix):
    sched, _ = make_scheduler(disable_radix_cache=disable_radix, chunked_prefill_size=8)
    long = greq("long", list(range(1, 41)), max_new=5, ignore_eos=True)
    other = greq("other", [3, 3, 3], max_new=6, ignore_eos=True)
    toks, reasons, _ = drive(sched, {0: [long], 4: [other]}, aborts={2: ["long"]})
    assert toks["long"] == [] and "long" not in reasons
    assert_all_correct([other], toks, reasons)
    sched.check_memory()


# ----------------------------------------------------------------------------- fuzz


def _fuzz_params():
    out = []
    for disable_radix in (True, False):
        for page_size in (1, 4):
            for chunk in (None, 16):
                marks = list(BASE)
                if not disable_radix:
                    marks.append(pytest.mark.radix)
                if chunk:
                    marks.append(pytest.mark.chunked)
                rid = f"{'chunkcache' if disable_radix else 'radix'}-p{page_size}-c{chunk}"
                out.append(pytest.param(disable_radix, page_size, chunk, marks=marks, id=rid))
    return out


@pytest.mark.parametrize("disable_radix,page_size,chunk", _fuzz_params())
def test_fuzz_random_workload(disable_radix, page_size, chunk):
    """Random arrivals (some sharing prefixes), random aborts, tight memory. Every request
    that is not aborted must produce exactly the reference output; nothing may leak."""
    rng = random.Random(f"{disable_radix}-{page_size}-{chunk}")
    sched, _ = make_scheduler(
        disable_radix_cache=disable_radix,
        page_size=page_size,
        max_total_tokens=320,
        max_running_requests=6,
        chunked_prefill_size=chunk,
        max_prefill_tokens=96,
    )
    prefixes = [[rng.randrange(1, VOCAB) for _ in range(rng.randint(5, 40))] for _ in range(4)]
    arrivals: dict[int, list[GenerateRequest]] = {}
    reqs = []
    for i in range(40):
        p = rng.choice(prefixes) + [rng.randrange(1, VOCAB) for _ in range(rng.randint(1, 25))]
        r = greq(f"r{i}", p, max_new=rng.randint(1, 25), ignore_eos=rng.random() < 0.7)
        reqs.append(r)
        arrivals.setdefault(rng.randint(0, 120), []).append(r)
    aborted = {r.rid for r in rng.sample(reqs, 6)}
    aborts: dict[int, list[str]] = {}
    for rid in aborted:
        aborts.setdefault(rng.randint(0, 150), []).append(rid)
    toks, reasons, _ = drive(sched, arrivals, aborts)
    for r in reqs:
        exp, why = expected(r)
        if r.rid in aborted:
            assert toks[r.rid] == exp[: len(toks[r.rid])], f"{r.rid}: wrong tokens before abort"
            if r.rid in reasons:  # finished before the abort arrived
                assert toks[r.rid] == exp and reasons[r.rid] == why
        else:
            assert toks[r.rid] == exp and reasons[r.rid] == why, r.rid
    sched.check_memory()
