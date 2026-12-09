"""Offline engine API (upstream ``sglang/srt/entrypoints/engine.py::Engine``).

    engine = Engine(model_path="~/models/Qwen3-0.6B")
    outs = engine.generate(["The capital of France is"], {"max_new_tokens": 16, "temperature": 0})

Drives an ``EngineProtocol`` implementation in-process: the naive engine (``engine="naive"``,
default until S4 lands) or the owner's ``Scheduler`` (``engine="scheduler"``).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

from zsgl.configs.model_config import ModelConfig
from zsgl.engine_protocol import EngineProtocol, GenerateRequest
from zsgl.server_args import ServerArgs


def build_engine(server_args: ServerArgs, model_runner=None) -> EngineProtocol:
    """Construct the configured engine (loading the model unless ``model_runner`` is given)."""
    from zsgl.model_executor.model_runner import ModelRunner

    if model_runner is None:
        config = ModelConfig.from_pretrained(server_args.model_path, server_args.dtype)
        model_runner = ModelRunner(config, server_args)
    if server_args.engine == "naive":
        from zsgl.managers.naive_engine import NaiveEngine

        return NaiveEngine(model_runner, server_args.max_running_requests)
    from zsgl.managers.scheduler import Scheduler

    if model_runner.req_to_token_pool is None:
        model_runner.init_memory_pool()
    return Scheduler(server_args, model_runner)


def run_to_completion(
    engine: EngineProtocol, requests: Sequence[GenerateRequest]
) -> dict[str, list[int]]:
    """Add all requests, step until done, return generated token ids per rid."""
    out: dict[str, list[int]] = {r.rid: [] for r in requests}
    for r in requests:
        engine.add_request(r)
    while engine.has_unfinished():
        for o in engine.step():
            if o.token_id >= 0:
                out[o.rid].append(o.token_id)
    return out


class Engine:
    def __init__(self, server_args: ServerArgs | None = None, **kwargs: Any) -> None:
        self.server_args = server_args or ServerArgs(**kwargs)
        self.engine = build_engine(self.server_args)
        self._tokenizer = None
        self._ids = itertools.count()

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            sa = self.server_args
            self._tokenizer = AutoTokenizer.from_pretrained(sa.tokenizer_path or sa.model_path)
        return self._tokenizer

    def generate(
        self,
        prompt: str | list[str] | None = None,
        sampling_params: dict | list[dict] | None = None,
        input_ids: list[int] | list[list[int]] | None = None,
    ) -> dict | list[dict]:
        """Returns ``{"text", "output_ids", "meta_info"}`` per prompt (a list for batch input)."""
        single = isinstance(prompt, str) or (
            input_ids is not None and input_ids and isinstance(input_ids[0], int)
        )
        if input_ids is None:
            prompts = [prompt] if isinstance(prompt, str) else list(prompt or [])
            ids = [self.tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        else:
            ids = [input_ids] if single else list(input_ids)
        params = sampling_params or {}
        params = params if isinstance(params, list) else [params] * len(ids)
        reqs = [
            GenerateRequest(rid=f"offline-{next(self._ids)}", input_ids=list(x), **p)
            for x, p in zip(ids, params, strict=True)
        ]
        outs = run_to_completion(self.engine, reqs)
        results = []
        for r in reqs:
            toks = outs[r.rid]
            text = self.tokenizer.decode(toks) if input_ids is None else None
            results.append(
                {
                    "text": text,
                    "output_ids": toks,
                    "meta_info": {
                        "prompt_tokens": len(r.input_ids),
                        "completion_tokens": len(toks),
                    },
                }
            )
        return results[0] if single else results
