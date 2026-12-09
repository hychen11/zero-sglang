"""S2 sampler tests (CPU)."""

from __future__ import annotations

import pytest
import torch

from zsgl.layers.sampler import Sampler, top_k_top_p_renorm
from zsgl.sampling.sampling_batch_info import SamplingBatchInfo
from zsgl.sampling.sampling_params import TOP_K_ALL, SamplingParams


def _info(*params: SamplingParams, vocab=50):
    return SamplingBatchInfo.from_params(list(params), vocab)


def test_temperature_zero_is_greedy():
    sp = SamplingParams(temperature=0.0)
    assert sp.is_greedy and sp.top_k == 1
    assert SamplingParams(temperature=0.7).top_k == TOP_K_ALL


def test_verify_rejects_bad_params():
    for kwargs in ({"top_p": 0.0}, {"top_p": 1.5}, {"top_k": 0}, {"max_new_tokens": -1}):
        with pytest.raises(ValueError):
            SamplingParams(**kwargs).verify()


def test_all_greedy_batch_is_argmax():
    logits = torch.randn(4, 50)
    out = Sampler()(logits, _info(*[SamplingParams(temperature=0)] * 4))
    assert torch.equal(out, logits.argmax(-1))


def test_mixed_batch_greedy_rows_stay_argmax():
    torch.manual_seed(0)
    logits = torch.randn(3, 50)
    info = _info(
        SamplingParams(temperature=0),
        SamplingParams(temperature=1.0),
        SamplingParams(temperature=0.5, top_k=1),
    )
    for _ in range(20):
        out = Sampler()(logits, info)
        assert out[0] == logits[0].argmax() and out[2] == logits[2].argmax()


def test_top_k_one_equals_greedy_with_temperature():
    torch.manual_seed(1)
    logits = torch.randn(8, 50)
    info = _info(*[SamplingParams(temperature=1.3, top_k=1)] * 8)
    assert torch.equal(Sampler()(logits, info), logits.argmax(-1))


def test_top_k_top_p_renorm_masks_correctly():
    probs = torch.tensor([[0.5, 0.2, 0.15, 0.1, 0.05]])
    out = top_k_top_p_renorm(probs, torch.tensor([3]), torch.tensor([1.0]))
    assert torch.allclose(out, torch.tensor([[0.5, 0.2, 0.15, 0, 0]]) / 0.85)
    out = top_k_top_p_renorm(probs, torch.tensor([5]), torch.tensor([0.6]))
    # 0.5 < 0.6 so the second token is still needed to reach 0.6
    assert torch.allclose(out, torch.tensor([[0.5, 0.2, 0, 0, 0]]) / 0.7)
    out = top_k_top_p_renorm(probs, torch.tensor([5]), torch.tensor([0.3]))
    assert torch.allclose(out, torch.tensor([[1.0, 0, 0, 0, 0]]))


def test_sampling_distribution_follows_top_p():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]])).repeat(4000, 1)
    info = SamplingBatchInfo.from_params([SamplingParams(temperature=1.0, top_p=0.8)] * 4000, 4)
    out = Sampler()(logits, info, generator=torch.Generator().manual_seed(0))
    freq = torch.bincount(out, minlength=4).float() / len(out)
    assert freq[2] == 0 and freq[3] == 0
    assert abs(freq[0].item() - 0.5 / 0.8) < 0.03
