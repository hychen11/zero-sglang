"""X4 (S9 follow-up): what fusing RMSNorm and RoPE with ``torch.compile`` would add.

An experiment only: the engine does not use these fused versions. They are patched in here, and
the CUDA graphs are captured again so that they record the fused kernels.
See notes/kernel_fusion.md.

    python benchmark/experiments/x4_kernel_fusion.py
"""

from __future__ import annotations

import json
import statistics
import tempfile

import torch
from torch.profiler import ProfilerActivity, profile
from x4_cuda_graph import decode_step_ms

from zsgl.entrypoints.engine import build_engine
from zsgl.layers.layernorm import RMSNorm
from zsgl.layers.rotary_embedding import RotaryEmbedding
from zsgl.server_args import ServerArgs

BATCH_SIZES = (1, 32, 128)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.to(torch.float32)
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x32.to(x.dtype)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def use_fused_kernels() -> None:
    norm_c, rope_c = (torch.compile(f, dynamic=True) for f in (rms_norm, rope))
    RMSNorm._norm = lambda self, x: norm_c(x, self.weight, self.variance_epsilon)
    RotaryEmbedding._apply = lambda self, x, cos, sin: rope_c(x, cos, sin)


def measure(engine, name: str, reference: dict) -> None:
    runner = engine.model_runner
    graphs = runner.graph_runner
    for bs in BATCH_SIZES:
        for mode, graph_runner in (("eager", None), ("graph", graphs)):
            runner.graph_runner = graph_runner
            decode_step_ms(engine, bs, 128, 16)  # warmup
            runs = [decode_step_ms(engine, bs, 128, 128) for _ in range(3)]
            outs = runs[0][1]
            same = sum(a == b for a, b in zip(outs, reference.setdefault(bs, outs), strict=True))
            ms = round(statistics.median(r[0] for r in runs), 2)
            print({"ops": name, "bs": bs, "mode": mode, "ms": ms, "same": f"{same}/{bs}"})


def kernels_per_step(engine) -> float:
    """Extra kernels of 10 extra eager decode steps, divided by 10."""
    engine.model_runner.graph_runner = None

    def count(max_new: int) -> int:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            decode_step_ms(engine, 8, 32, max_new)
        with tempfile.NamedTemporaryFile(suffix=".json") as f:
            prof.export_chrome_trace(f.name)
            events = json.load(open(f.name))["traceEvents"]
        return sum(e.get("cat") == "kernel" for e in events)

    count(5)  # the first profile of a process can miss kernels; this also warms up the shapes
    return (count(15) - count(5)) / 10


def main() -> None:
    engine = build_engine(ServerArgs(disable_radix_cache=True, cuda_graph_max_bs=128))
    runner, reference = engine.model_runner, {}
    plain = RMSNorm._norm, RotaryEmbedding._apply
    measure(engine, "plain", reference)

    runner.graph_runner = None
    torch.cuda.empty_cache()
    use_fused_kernels()
    runner.init_cuda_graphs()
    measure(engine, "fused", reference)

    # last: once used, the profiler slows down every later launch
    counts = {"fused": kernels_per_step(engine)}
    RMSNorm._norm, RotaryEmbedding._apply = plain
    counts["plain"] = kernels_per_step(engine)
    print({"kernels_per_decode_step": counts})


if __name__ == "__main__":
    main()
