"""X4 (S6): chunked prefill. What does ``--chunked-prefill-size`` change?

Short requests are decoding when long prompts arrive. For every chunk size (0 = off) report the
peak memory above the idle level, the longest prefill step, the decode requests' inter-token
latency (ITL), the time until the long prompts' first token, and the output throughput. One model,
one KV pool, radix cache off (so repeated prompts are computed every time), one warmup run, then
the median of ``--repeats`` runs. Report: benchmark/results/x4_chunked_prefill.md

    python benchmark/experiments/x4_chunked_prefill.py

ServerArgs flags (``--dtype`` ...) are accepted too.
"""

from __future__ import annotations

import argparse
import itertools
import random
import statistics
import time

import torch

from zsgl.engine_protocol import GenerateRequest
from zsgl.entrypoints.engine import build_engine
from zsgl.server_args import ServerArgs

_run_ids = itertools.count()


def quantile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def run_once(engine, args, chunk: int) -> dict[str, float]:
    engine.chunked_prefill_size = chunk or None
    rng = random.Random(0)
    run = next(_run_ids)  # rids must differ between runs

    def req(rid: str, n_in: int, n_out: int) -> GenerateRequest:
        ids = [rng.randrange(100, 10000) for _ in range(n_in)]
        return GenerateRequest(
            rid=f"{rid}-{run}",
            input_ids=ids,
            max_new_tokens=n_out,
            temperature=0.0,
            ignore_eos=True,
        )

    for i in range(args.num_short):
        engine.add_request(req(f"s{i}", args.short_len, args.short_out))
    longs = [req(f"l{i}", args.long_len, args.long_out) for i in range(args.num_long)]

    torch.cuda.synchronize()
    idle = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    last: dict[str, float] = {}
    itl: list[float] = []
    prefill_steps: list[float] = []
    n_out = steps = 0
    t_long = t_first = 0.0
    start = time.perf_counter()
    while engine.has_unfinished():
        if steps == args.inject_step:
            t_long = time.perf_counter()
            for r in longs:
                engine.add_request(r)
        t0 = time.perf_counter()
        outs = engine.step()  # ends with .tolist(), so the GPU work is done
        now = time.perf_counter()
        if engine.cur_batch is not None and engine.cur_batch.extend_num_tokens:
            prefill_steps.append(now - t0)
        for o in outs:
            n_out += 1
            if o.rid.startswith("s"):
                if o.rid in last:
                    itl.append(now - last[o.rid])
                last[o.rid] = now
            elif o.rid not in last:
                last[o.rid] = now
                t_first = now  # first token of the last long prompt
        steps += 1
    dt = time.perf_counter() - start
    engine.check_memory()
    return {
        "peak_mib": (torch.cuda.max_memory_allocated() - idle) / 2**20,
        "max_prefill_step_ms": max(prefill_steps) * 1e3,
        "prefill_steps": len(prefill_steps),
        "itl_p50_ms": quantile(itl, 0.5) * 1e3,
        "itl_max_ms": max(itl) * 1e3,
        "long_ttft_ms": (t_first - t_long) * 1e3,
        "tok_per_s": n_out / dt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ServerArgs.add_cli_args(ap)
    ap.set_defaults(disable_radix_cache=True, mem_fraction_static=0.4)
    ap.add_argument("--chunks", type=int, nargs="+", default=[0, 2048, 512, 128])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--num-short", type=int, default=8)
    ap.add_argument("--short-len", type=int, default=32)
    ap.add_argument("--short-out", type=int, default=64)
    ap.add_argument("--num-long", type=int, default=2)
    ap.add_argument("--long-len", type=int, default=8000)
    ap.add_argument("--long-out", type=int, default=8)
    ap.add_argument("--inject-step", type=int, default=20)
    args = ap.parse_args()
    engine = build_engine(ServerArgs.from_cli_args(args))
    run_once(engine, args, 0)  # warmup
    run_once(engine, args, 512)
    for chunk in args.chunks:
        runs = [run_once(engine, args, chunk) for _ in range(args.repeats)]
        med = {k: round(statistics.median(r[k] for r in runs), 1) for k in runs[0]}
        spread = [round(r["tok_per_s"], 1) for r in runs]
        print({"chunk": chunk or "off", **med, "tok_per_s_runs": spread}, flush=True)


if __name__ == "__main__":
    main()
