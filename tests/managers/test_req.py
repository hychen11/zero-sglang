"""Agent-side pieces of schedule_batch.py: Req bookkeeping and ScheduleBatch helpers."""

from __future__ import annotations

from zsgl.managers.schedule_batch import FINISH_LENGTH, Req, ScheduleBatch
from zsgl.sampling.sampling_params import SamplingParams


def _req(**sp):
    return Req("r", [1, 2, 3], SamplingParams(**sp), eos_token_ids=[9])


def test_check_finished_length():
    r = _req(max_new_tokens=2)
    r.output_ids = [5]
    r.check_finished()
    assert not r.finished()
    r.output_ids.append(6)
    r.check_finished()
    assert isinstance(r.finished_reason, FINISH_LENGTH) and r.finished_reason.reason == "length"


def test_check_finished_eos_and_stop():
    r = _req(max_new_tokens=10)
    r.output_ids = [9]
    r.check_finished()
    assert r.finished_reason.reason == "stop"
    r = _req(max_new_tokens=10, ignore_eos=True)
    r.output_ids = [9]
    r.check_finished()
    assert not r.finished()
    r = _req(max_new_tokens=10, stop_token_ids=[4])
    r.output_ids = [4]
    r.check_finished()
    assert r.finished_reason.reason == "stop"


def test_length_wins_over_eos_on_the_last_token():
    r = _req(max_new_tokens=1)
    r.output_ids = [9]
    r.check_finished()
    assert r.finished_reason.reason == "length"


def test_req_initial_kv_state():
    r = _req()
    assert r.seqlen == 3 and r.req_pool_idx is None and r.kv_allocated_len == 0
    assert r.cache_protected_len == 0 and r.prefix_indices.numel() == 0 and r.is_chunked == 0


def test_schedule_batch_helpers():
    reqs = [_req(temperature=0), Req("b", [4], SamplingParams(temperature=0.5, top_k=5))]
    b = ScheduleBatch.init_new(reqs, None, None, None, vocab_size=100)
    assert b.batch_size() == 2 and not b.is_empty()
    info = b.sampling_info
    assert info.top_ks.tolist() == [1, 5] and not info.is_all_greedy
    assert ScheduleBatch.init_new([], None, None, None).is_empty()
