"""Offline throughput benchmark (mini-sglang ``benchmark/offline/bench.py`` setting).

Random prompts with input / output lengths drawn from [min_len, max_len], ``ignore_eos``,
all submitted at once to the engine; reports output tokens/s.

    python benchmark/offline/bench.py --engine scheduler                  # S4 acceptance (256 seqs)
    python benchmark/offline/bench.py --engine naive --num-seqs 2 --max-len 32   # smoke test
"""

from __future__ import annotations

import argparse
import random
import time

from zsgl.engine_protocol import GenerateRequest
from zsgl.entrypoints.engine import build_engine, run_to_completion
from zsgl.server_args import ServerArgs


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ServerArgs.add_cli_args(ap)
    ap.add_argument("--num-seqs", type=int, default=256)
    ap.add_argument("--min-len", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    sa = ServerArgs.from_cli_args(args)
    engine = build_engine(sa)
    rng = random.Random(args.seed)
    vocab = 10000
    reqs = [
        GenerateRequest(
            rid=f"b{i}",
            input_ids=[
                rng.randrange(100, vocab) for _ in range(rng.randint(args.min_len, args.max_len))
            ],
            max_new_tokens=rng.randint(args.min_len, args.max_len),
            temperature=0.0,
            ignore_eos=True,
        )
        for i in range(args.num_seqs)
    ]
    t0 = time.perf_counter()
    out = run_to_completion(engine, reqs)
    dt = time.perf_counter() - t0
    n_out = sum(len(v) for v in out.values())
    n_in = sum(len(r.input_ids) for r in reqs)
    result = {
        "engine": sa.engine,
        "num_seqs": args.num_seqs,
        "input_tokens": n_in,
        "output_tokens": n_out,
        "seconds": round(dt, 2),
        "output_tok_per_s": round(n_out / dt, 1),
    }
    print(result)
    return result


if __name__ == "__main__":
    main()
