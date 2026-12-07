"""Smoke tests for the HF-parity harness itself (tests/utils/hf_reference.py)."""

import pytest
import torch

from tests.utils.hf_reference import (
    HFGreedyResult,
    assert_close_logits,
    assert_same_tokens,
    encode,
    hf_greedy,
    hf_logits,
)


def test_assert_same_tokens_reports_divergence():
    ref = HFGreedyResult(prompt_ids=[[1]], output_ids=[[1, 2, 3, 4]])
    assert_same_tokens([[1, 2, 3, 4]], ref)
    with pytest.raises(AssertionError, match="first divergence at generated token 2"):
        assert_same_tokens([[1, 2, 9, 4]], ref)
    with pytest.raises(AssertionError, match="lengths 2 vs 4"):
        assert_same_tokens([[1, 2]], ref)


def test_assert_close_logits():
    a = torch.zeros(2, 3)
    assert_close_logits(a, a + 1e-4, atol=1e-3)
    with pytest.raises(AssertionError, match="max"):
        assert_close_logits(a, a + 1, atol=1e-3)


@pytest.mark.model
def test_encode_uses_local_tokenizer(qwen3_path):
    ids = encode(qwen3_path, ["Hello", [1, 2, 3]])
    assert ids[1] == [1, 2, 3]
    assert ids[0] and all(isinstance(t, int) for t in ids[0])


@pytest.mark.gpu
@pytest.mark.model
def test_hf_greedy_is_deterministic_and_consistent_with_logits(qwen3_path):
    a = hf_greedy(qwen3_path, max_new_tokens=16)
    b = hf_greedy(qwen3_path, max_new_tokens=16)
    assert_same_tokens(b.output_ids, a)
    assert all(len(o) > 0 for o in a.output_ids)
    # the first generated token is the argmax of the last-position logits
    ids = a.prompt_ids[0]
    logits = hf_logits(qwen3_path, ids)
    assert logits.shape[0] == len(ids)
    assert int(logits[-1].argmax()) == a.output_ids[0][0]
