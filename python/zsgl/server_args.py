"""Server / engine arguments (upstream ``sglang/srt/server_args.py::ServerArgs``).

Field and flag names follow SGLang (``--model-path``, ``--page-size``,
``--mem-fraction-static``, ``--chunked-prefill-size``, ``--disable-radix-cache`` ...).
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass


@dataclass
class ServerArgs:
    model_path: str = "~/models/Qwen3-0.6B"
    tokenizer_path: str | None = None
    served_model_name: str | None = None
    host: str = "127.0.0.1"
    port: int = 30000
    dtype: str = "auto"
    device: str = "cuda"
    load_format: str = "auto"  # auto | dummy
    # which engine serves requests: the batching Scheduler (S4) or the naive recompute engine (S1)
    engine: str = "scheduler"
    # attention (S8): auto | flashinfer | torch_native; the other two override one phase
    attention_backend: str = "auto"
    prefill_attention_backend: str | None = None
    decode_attention_backend: str | None = None
    # CUDA graph for decode (S9); larger batches than cuda_graph_max_bs (default 256) run eagerly
    disable_decode_cuda_graph: bool = False
    cuda_graph_max_bs: int | None = None
    # memory (S5)
    page_size: int = 1
    mem_fraction_static: float = 0.85
    max_total_tokens: int | None = None
    max_running_requests: int = 256
    context_length: int | None = None
    # scheduling (S4 / S6)
    schedule_policy: str = "fcfs"
    max_prefill_tokens: int = 16384
    chunked_prefill_size: int | None = None  # None / -1: chunked prefill off
    # prefix cache (S7)
    disable_radix_cache: bool = False
    radix_eviction_policy: str = "lru"
    random_seed: int = 0

    def __post_init__(self) -> None:
        if self.chunked_prefill_size is not None and self.chunked_prefill_size <= 0:
            self.chunked_prefill_size = None
        if self.page_size < 1:
            raise ValueError("page_size must be >= 1")
        if self.chunked_prefill_size is not None:
            # Chunks end on a page boundary, so a smaller budget would cut every chunk to 0.
            for name in ("chunked_prefill_size", "max_prefill_tokens"):
                if getattr(self, name) < self.page_size:
                    raise ValueError(
                        f"{name} ({getattr(self, name)}) must be >= page_size "
                        f"({self.page_size}) when chunked prefill is on"
                    )
        if self.cuda_graph_max_bs is not None and self.cuda_graph_max_bs < 1:
            raise ValueError("cuda_graph_max_bs must be >= 1 (see --disable-decode-cuda-graph)")
        if self.engine not in ("naive", "scheduler"):
            raise ValueError(f"engine must be 'naive' or 'scheduler', got {self.engine!r}")

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser) -> None:
        for f in dataclasses.fields(ServerArgs):
            flag = "--" + f.name.replace("_", "-")
            default = f.default
            if f.type in ("bool", bool):
                parser.add_argument(flag, action="store_true", default=default)
            elif f.type in ("int", int):
                parser.add_argument(flag, type=int, default=default)
            elif f.type in ("float", float):
                parser.add_argument(flag, type=float, default=default)
            elif f.type in ("int | None",):
                parser.add_argument(flag, type=int, default=default)
            else:
                parser.add_argument(flag, type=str, default=default)

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> ServerArgs:
        return cls(**{f.name: getattr(args, f.name) for f in dataclasses.fields(cls)})


def prepare_server_args(argv: list[str] | None = None) -> ServerArgs:
    parser = argparse.ArgumentParser(prog="python -m zsgl")
    ServerArgs.add_cli_args(parser)
    return ServerArgs.from_cli_args(parser.parse_args(argv))
