"""Stage-1 baseline engine: recompute the whole sequence every step, no KV cache.

🤖 agent-written. It implements ``EngineProtocol`` with the same ``Req`` / ``Sampler`` /
finish logic as the real scheduler but no pools, so the HTTP server and the offline
``Engine`` work before the owner's S4/S5 land (``--engine naive``). O(n^2) per request;
every running request advances one token per ``step()``.
"""

from __future__ import annotations

import torch

from zsgl.engine_protocol import GenerateRequest, StepOutput
from zsgl.managers.schedule_batch import FINISH_LENGTH, Req
from zsgl.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from zsgl.sampling.sampling_batch_info import SamplingBatchInfo
from zsgl.sampling.sampling_params import SamplingParams


class NaiveEngine:
    def __init__(self, model_runner, max_running_requests: int | None = None) -> None:
        self.model_runner = model_runner
        self.model_config = model_runner.model_config
        self.max_running_requests = max_running_requests
        self.max_req_len = self.model_config.context_len
        self.waiting: list[Req] = []
        self.running: list[Req] = []

    def add_request(self, req: GenerateRequest) -> None:
        if not req.input_ids:
            raise ValueError("input_ids must not be empty")
        if req.rid in {r.rid for r in self.waiting + self.running}:
            raise ValueError(f"duplicate rid {req.rid!r}")
        max_new = min(req.max_new_tokens, self.max_req_len - len(req.input_ids))
        if max_new < 1:
            raise ValueError("prompt leaves no room under the context length")
        sp = SamplingParams(
            max_new_tokens=max_new,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            stop_token_ids=req.stop_token_ids,
            ignore_eos=req.ignore_eos,
        )
        sp.verify()
        self.waiting.append(Req(req.rid, req.input_ids, sp, self.model_config.eos_token_ids))

    @torch.inference_mode()
    def _next_token(self, req: Req) -> int:
        mr = self.model_runner
        ids = req.origin_input_ids + req.output_ids
        fb = ForwardBatch.build(
            ForwardMode.EXTEND,
            ids,
            [len(ids)],
            attn_backend=mr.attn_backend,
            sampling_info=SamplingBatchInfo.from_params(
                [req.sampling_params], self.model_config.vocab_size, mr.device
            ),
            device=mr.device,
        )
        return int(mr.sample(mr.forward(fb), fb)[0])

    def step(self) -> list[StepOutput]:
        while self.waiting and (
            self.max_running_requests is None or len(self.running) < self.max_running_requests
        ):
            self.running.append(self.waiting.pop(0))
        outputs = []
        for req in list(self.running):
            if req.sampling_params.max_new_tokens == 0:
                req.finished_reason = FINISH_LENGTH()
                tok = -1
            else:
                tok = self._next_token(req)
                req.output_ids.append(tok)
                req.check_finished()
            done = req.finished()
            outputs.append(
                StepOutput(req.rid, tok, done, req.finished_reason.reason if done else None)
            )
            if done:
                self.running.remove(req)
        return outputs

    def abort(self, rid: str) -> None:
        self.waiting = [r for r in self.waiting if r.rid != rid]
        self.running = [r for r in self.running if r.rid != rid]

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)
