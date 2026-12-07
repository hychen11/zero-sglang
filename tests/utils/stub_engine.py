"""A deterministic fake engine implementing ``zsgl.engine_protocol.EngineProtocol``.

Stage 3 builds the HTTP server against it before a real engine exists. Request
``r`` emits ``r.input_ids[i % len(input_ids)]`` at its i-th step (so outputs are
predictable), one token per ``step()``, and finishes with ``"length"`` after
``max_new_tokens`` tokens or with ``"stop"`` on a token in ``stop_token_ids``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from zsgl.engine_protocol import GenerateRequest, StepOutput


@dataclass
class _Running:
    req: GenerateRequest
    produced: int = 0


class StubEngine:
    def __init__(self, step_delay: float = 0.0) -> None:
        self.step_delay = step_delay
        self._running: dict[str, _Running] = {}
        self.num_steps = 0

    def add_request(self, req: GenerateRequest) -> None:
        if req.rid in self._running:
            raise ValueError(f"duplicate rid {req.rid!r}")
        if not req.input_ids:
            raise ValueError("input_ids must not be empty")
        self._running[req.rid] = _Running(req)

    def step(self) -> list[StepOutput]:
        if self.step_delay:
            time.sleep(self.step_delay)
        self.num_steps += 1
        outputs = []
        for rid, run in list(self._running.items()):
            ids = run.req.input_ids
            token = ids[run.produced % len(ids)]
            run.produced += 1
            reason = None
            if token in run.req.stop_token_ids:
                reason = "stop"
            elif run.produced >= run.req.max_new_tokens:
                reason = "length"
            outputs.append(StepOutput(rid, token, reason is not None, reason))
            if reason is not None:
                del self._running[rid]
        return outputs

    def abort(self, rid: str) -> None:
        self._running.pop(rid, None)

    def has_unfinished(self) -> bool:
        return bool(self._running)
