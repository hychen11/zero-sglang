"""X4 baseline (before S8): decode attention one request at a time vs padded into one call.

``loop`` is the repo's torch_native backend. ``padded`` is an experiment-only replacement of its
``forward_decode``: gather every request's KV padded to the longest one, mask, one SDPA call per
layer. Prefill is the same in both. Report: benchmark/results/x4_attention_baseline.md

    python benchmark/experiments/x4_attention_baseline.py --num-seqs 64 --min-len 50 --max-len 200

Flags other than ``--mode`` / ``--profile`` go to benchmark/offline/bench.py.
"""

from __future__ import annotations

import argparse
import cProfile
import gc
import pstats
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "offline"))
import bench  # noqa: E402

from zsgl.layers.attention.torch_native_backend import TorchNativeAttnBackend  # noqa: E402


def padded_decode(self, q, k, v, layer, fb, save_kv_cache=True):
    n = q.shape[0]
    q = q.view(n, layer.tp_q_head_num, layer.head_dim)
    k = k.view(n, layer.tp_k_head_num, layer.head_dim)
    v = v.view(n, layer.tp_v_head_num, layer.head_dim)
    self._save(k, v, layer, fb, save_kv_cache)
    cached = getattr(fb, "_padded", None)  # rows and mask are the same for every layer
    if cached is None:
        longest = max(fb.seq_lens_cpu)
        lens = torch.tensor(list(fb.seq_lens_cpu), device=q.device)
        mask = torch.arange(longest, device=q.device)[None] < lens[:, None]
        rows = fb.req_to_token_pool.req_to_token[fb.req_pool_indices.long(), :longest].long()
        cached = fb._padded = (rows * mask, mask[:, None, None, :])
    rows, mask = cached
    pool = fb.token_to_kv_pool
    ks = pool.get_key_buffer(layer.layer_id)[rows].transpose(1, 2).to(q.dtype)
    vs = pool.get_value_buffer(layer.layer_id)[rows].transpose(1, 2).to(q.dtype)
    out = F.scaled_dot_product_attention(
        q.unsqueeze(2),
        ks,
        vs,
        attn_mask=mask,
        scale=layer.scaling,
        enable_gqa=q.shape[1] != k.shape[1],
    )
    return out.squeeze(2).reshape(n, -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["loop", "padded", "both"], default="both")
    ap.add_argument("--profile", action="store_true", help="cProfile the generation loop")
    args, bench_args = ap.parse_known_args()

    impls = {"loop": TorchNativeAttnBackend.forward_decode, "padded": padded_decode}
    fixed = ["--engine", "scheduler", "--attention-backend", "torch_native"]
    fixed += ["--mem-fraction-static", "0.4"]
    outputs: dict[str, dict] = {}
    run = bench.run_to_completion

    for mode in impls if args.mode == "both" else [args.mode]:

        def captured(engine, reqs, mode=mode):
            prof = cProfile.Profile()
            if args.profile:
                prof.enable()
            outputs[mode] = run(engine, reqs)
            if args.profile:
                prof.disable()
                pstats.Stats(prof).sort_stats("cumtime").print_stats("zsgl", 22)
            return outputs[mode]

        TorchNativeAttnBackend.forward_decode = impls[mode]
        bench.run_to_completion = captured
        print(f"[{mode}]", flush=True)
        bench.main([*fixed, *bench_args])
        gc.collect()
        torch.cuda.empty_cache()

    if len(outputs) == 2:
        a, b = outputs["loop"], outputs["padded"]
        same = sum(list(a[r]) == list(b[r]) for r in a)
        print(f"identical outputs: {same} / {len(a)}")


if __name__ == "__main__":
    main()
