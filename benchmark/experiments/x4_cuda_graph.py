"""X4 (S9): decode step time with and without CUDA graphs, per batch size.

One engine; ``eager`` switches the graph runner off. All requests have the same length, so every
decode step runs the full batch. Reports the median step time (= time per output token of each
request, TPOT) of the median run. Report: benchmark/results/x4_cuda_graph.md

    python benchmark/experiments/x4_cuda_graph.py
"""

from __future__ import annotations

import argparse
import itertools
import random
import statistics
import time

from zsgl.engine_protocol import GenerateRequest
from zsgl.entrypoints.engine import build_engine
from zsgl.server_args import ServerArgs

_run_ids = itertools.count()


def decode_step_ms(engine, bs: int, prompt_len: int, max_new: int):
    run, rng = next(_run_ids), random.Random(0)
    reqs = [
        GenerateRequest(
            f"{run}-{i}",
            [rng.randrange(100, 10000) for _ in range(prompt_len)],
            max_new_tokens=max_new,
            temperature=0.0,
            ignore_eos=True,
        )
        for i in range(bs)
    ]
    out: dict[str, list[int]] = {r.rid: [] for r in reqs}
    for r in reqs:
        engine.add_request(r)
    steps = []
    while engine.has_unfinished():
        t0 = time.perf_counter()
        for o in engine.step():  # ends with .tolist(), so the GPU work is done
            out[o.rid].append(o.token_id)
        if engine.cur_batch is not None and engine.cur_batch.forward_mode.is_decode():
            steps.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(steps), list(out.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ServerArgs.add_cli_args(ap)
    ap.set_defaults(disable_radix_cache=True)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 128])
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    engine = build_engine(ServerArgs.from_cli_args(args))
    runner = engine.model_runner
    graphs = runner.graph_runner
    assert graphs is not None, "CUDA graphs are off for these arguments"
    for bs in args.batch_sizes:
        row, outs = {"bs": bs}, []
        for name, graph_runner in (("eager", None), ("graph", graphs)):
            runner.graph_runner = graph_runner
            decode_step_ms(engine, bs, args.prompt_len, 16)  # warmup
            runs = [
                decode_step_ms(engine, bs, args.prompt_len, args.max_new)
                for _ in range(args.repeats)
            ]
            row[f"{name}_ms"] = round(statistics.median(r[0] for r in runs), 2)
            outs.append(runs[0][1])
        row["speedup"] = round(row["eager_ms"] / row["graph_ms"], 2)
        row["same_outputs"] = f"{sum(a == b for a, b in zip(*outs, strict=True))}/{bs}"
        print(row, flush=True)


if __name__ == "__main__":
    main()
