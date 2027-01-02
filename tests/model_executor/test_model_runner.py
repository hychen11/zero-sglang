"""ModelRunner pieces that do not need the owner's pools."""

from __future__ import annotations

import pytest
import torch

from zsgl.mem_cache.memory_pool import kv_bytes_per_token
from zsgl.model_executor.model_runner import compute_max_total_num_tokens


def test_kv_bytes_per_token_qwen3_0_6b():
    # 8 kv heads * 128 dim * 28 layers * (K + V) * 2 bytes
    assert kv_bytes_per_token(8, 128, 28, torch.bfloat16) == 8 * 128 * 28 * 2 * 2


def test_max_total_num_tokens_formula():
    gib = 1 << 30
    # 32 GiB card, 30 GiB free after weights, 0.85 static -> 30 - 32*0.15 = 25.2 GiB for KV
    n = compute_max_total_num_tokens(32 * gib, 30 * gib, 0.85, 114688, page_size=1)
    assert n == int((30 - 32 * 0.15) * gib // 114688)
    assert compute_max_total_num_tokens(32 * gib, 30 * gib, 0.85, 114688, 16) % 16 == 0
    assert compute_max_total_num_tokens(32 * gib, 30 * gib, 0.85, 114688, 1, 1000) == 1000


def test_max_total_num_tokens_errors_when_no_room():
    with pytest.raises(RuntimeError, match="mem-fraction-static"):
        compute_max_total_num_tokens(8 << 30, 1 << 30, 0.5, 1024)


def test_server_args_cli_roundtrip():
    from zsgl.server_args import prepare_server_args

    sa = prepare_server_args(
        [
            "--model-path",
            "/m",
            "--page-size",
            "16",
            "--disable-radix-cache",
            "--chunked-prefill-size",
            "-1",
            "--mem-fraction-static",
            "0.5",
            "--max-total-tokens",
            "4096",
        ]
    )
    assert sa.model_path == "/m" and sa.page_size == 16 and sa.disable_radix_cache
    assert sa.chunked_prefill_size is None and sa.mem_fraction_static == 0.5
    assert sa.max_total_tokens == 4096 and sa.engine == "scheduler"


@pytest.mark.parametrize("name", ["chunked_prefill_size", "max_prefill_tokens"])
def test_server_args_chunk_budget_must_hold_a_page(name):
    from zsgl.server_args import ServerArgs

    args = {"page_size": 16, "chunked_prefill_size": 64, "max_prefill_tokens": 64}
    with pytest.raises(ValueError, match=name):
        ServerArgs(**{**args, name: 15})
    ServerArgs(**{**args, name: 16})
    # chunking off: the first request of a step may exceed max_prefill_tokens, so it is fine
    ServerArgs(page_size=16, max_prefill_tokens=8)
