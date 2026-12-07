"""The contract between the HTTP front end (Stage 3) and the engine.

Stage 3 develops the server against ``tests.utils.stub_engine.StubEngine``;
Stage 2 provides a single-request engine and Stage 4's ``Scheduler`` a batching
one, both implementing this protocol. Change this file first (and update the
stub and its tests in the same PR) if the contract has to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class GenerateRequest:
    """One tokenized generation request as the engine sees it."""

    rid: str
    input_ids: list[int]
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    stop_token_ids: list[int] = field(default_factory=list)


@dataclass
class StepOutput:
    """One new token for one request, produced by a single ``step()``."""

    rid: str
    token_id: int
    finished: bool
    finish_reason: str | None = None  # "length" | "stop" | "abort" | None


@runtime_checkable
class EngineProtocol(Protocol):
    def add_request(self, req: GenerateRequest) -> None:
        """Queue a request. ``rid`` must be unique among unfinished requests."""

    def step(self) -> list[StepOutput]:
        """Run one engine iteration and return the tokens it produced."""

    def abort(self, rid: str) -> None:
        """Drop a request and free its resources. Unknown rids are ignored."""

    def has_unfinished(self) -> bool:
        """Whether any queued or running request has not finished yet."""
