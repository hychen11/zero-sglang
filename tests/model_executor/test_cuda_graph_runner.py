"""S9: decode through CUDA graphs must give the same tokens as eager decode."""

from __future__ import annotations

import random

import pytest
import torch

from tests.utils.fake_pools import FakeReqToTokenPool
from zsgl.engine_protocol import GenerateRequest
from zsgl.layers.attention.flashinfer_backend import build_page_table
from zsgl.model_executor.cuda_graph_runner import get_batch_sizes_to_capture
from zsgl.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from zsgl.server_args import ServerArgs


def test_batch_sizes_to_capture():
    assert get_batch_sizes_to_capture(1) == [1]
    assert get_batch_sizes_to_capture(6) == [1, 2, 4, 6]
    assert get_batch_sizes_to_capture(20) == [1, 2, 4, 8, 16, 20]
    assert get_batch_sizes_to_capture(256)[-1] == 256


def test_page_table_padding_points_at_page_zero():
    r2t = FakeReqToTokenPool(2, 16)
    r2t.req_to_token[1, :6] = torch.tensor([8, 9, 10, 11, 20, 21])
    fb = ForwardBatch.build(
        ForwardMode.DECODE, [1], [6], req_pool_indices=[1], req_to_token_pool=r2t
    )
    indices, indptr, last = build_page_table(fb, page_size=4, num_padding=2)
    assert indices.tolist() == [2, 5, 0, 0]
    assert indptr.tolist() == [0, 2, 3, 4]
    assert last.tolist() == [2, 1, 1]


def test_cuda_graph_max_bs_must_be_positive():
    with pytest.raises(ValueError, match="cuda_graph_max_bs"):
        ServerArgs(cuda_graph_max_bs=0)


# ------------------------------------------------------------------------- GPU


@pytest.fixture(scope="module")
def model(qwen3_path):
    from zsgl.configs.model_config import ModelConfig
    from zsgl.model_loader.loader import get_model

    pytest.importorskip("flashinfer")
    cfg = ModelConfig.from_pretrained(qwen3_path, "bfloat16")
    return cfg, get_model(cfg, "cuda")


def _scheduler(model, qwen3_path, **kw):
    from zsgl.managers.scheduler import Scheduler
    from zsgl.model_executor.model_runner import ModelRunner

    torch.cuda.empty_cache()
    sa = ServerArgs(
        model_path=str(qwen3_path), max_total_tokens=8000, mem_fraction_static=0.95, **kw
    )
    runner = ModelRunner(model[0], sa, model=model[1])
    runner.init_memory_pool()
    return Scheduler(sa, runner), runner


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("page_size", [1, 16])
def test_graph_equals_eager_with_the_same_padding(model, qwen3_path, page_size):
    """Batch sizes 11..1 with graphs up to 6: exact sizes, padded ones, and larger batches that
    fall back to eager. Every replay must equal, bit for bit, an eager forward padded to the same
    batch size. (Unpadded eager may differ in the last bf16 digits: matmul kernels depend on the
    batch size.)"""
    sched, runner = _scheduler(model, qwen3_path, page_size=page_size, cuda_graph_max_bs=6)
    graphs, forward = runner.graph_runner, runner.forward
    assert graphs.batch_sizes == [1, 2, 4, 6]
    seen = {"exact": 0, "padded": 0, "eager": 0}

    @torch.inference_mode()
    def checked_forward(fb):
        out = forward(fb)
        n = fb.batch_size
        if not graphs.can_run(fb):
            seen["eager"] += fb.forward_mode.is_decode()
            return out
        bs = min(b for b in graphs.batch_sizes if b >= n)
        seen["exact" if bs == n else "padded"] += 1
        replayed = out.next_token_logits.clone()
        padded = ForwardBatch(  # the fixed buffers still hold this batch
            forward_mode=ForwardMode.DECODE,
            batch_size=bs,
            input_ids=graphs.input_ids[:bs],
            positions=graphs.positions[:bs],
            seq_lens=None,
            seq_lens_cpu=[1] * bs,
            out_cache_loc=graphs.out_cache_loc[:bs],
            req_to_token_pool=runner.req_to_token_pool,
            token_to_kv_pool=runner.token_to_kv_pool,
            attn_backend=runner.attn_backend,
        )
        eager = model[1](padded.input_ids, padded.positions, padded).next_token_logits[:n]
        assert torch.equal(replayed, eager)
        return out

    runner.forward = checked_forward
    rng = random.Random(0)
    for i in range(11):  # finish at different steps, so the batch size shrinks
        ids = [rng.randrange(100, 10000) for _ in range(rng.randint(1, 120))]
        sched.add_request(
            GenerateRequest(f"r{i}", ids, max_new_tokens=4 + 3 * i, temperature=0, ignore_eos=True)
        )
    while sched.has_unfinished():
        sched.step()
    sched.check_memory()
    assert all(seen.values()), seen


@pytest.mark.gpu
@pytest.mark.model
def test_replay_writes_only_its_slots_and_slot_zero(model, qwen3_path):
    _, runner = _scheduler(model, qwen3_path, cuda_graph_max_bs=4)
    runner.req_to_token_pool.req_to_token[5, :3] = torch.tensor([7, 9, 30], device="cuda")
    k = runner.token_to_kv_pool.k_buffer[3]
    before = k.clone()
    fb = ForwardBatch.build(
        ForwardMode.DECODE,
        [11, 12, 13],
        [3, 3, 3],
        req_pool_indices=[5, 5, 5],
        out_cache_loc=[30, 31, 32],
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool=runner.token_to_kv_pool,
        attn_backend=runner.attn_backend,
        device="cuda",
    )
    out = runner.forward(fb)
    assert out.next_token_logits.shape == (3, model[0].vocab_size)
    changed = (k != before).flatten(1).any(1).nonzero().flatten().tolist()
    assert set(changed) <= {0, 30, 31, 32} and {30, 31, 32} <= set(changed)


@pytest.mark.gpu
@pytest.mark.model
def test_no_graph_with_torch_native_decode(model, qwen3_path):
    _, runner = _scheduler(model, qwen3_path, decode_attention_backend="torch_native")
    assert runner.graph_runner is None
