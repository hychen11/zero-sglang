"""HTTP front end (S3), single process (upstream ``sglang/srt/entrypoints/http_server.py``).

The engine (anything implementing ``EngineProtocol``) runs in one background thread that
loops ``step()``; requests talk to it through ``EngineLoop``:

* ``submit`` registers a per-rid ``asyncio.Queue`` and hands the request to the thread;
* the thread routes every ``StepOutput`` to its request's queue
  (``loop.call_soon_threadsafe``), so concurrent streams never mix;
* a client that disconnects (stream cancelled, or ``is_disconnected`` while waiting) gets
  its request aborted in the engine.

Endpoints: ``/health``, ``/v1/models``, ``/generate`` (SGLang native), ``/v1/completions``,
``/v1/chat/completions`` (both with ``stream``). Multi-process split comes in S11.
"""

# No ``from __future__ import annotations`` here: FastAPI must see real classes in the
# route signatures (``Request`` is imported inside ``create_app``).
import asyncio
import contextlib
import json
import logging
import threading
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from zsgl.engine_protocol import EngineProtocol, GenerateRequest, StepOutput

logger = logging.getLogger(__name__)


@dataclass
class _Error:
    message: str


class EngineLoop:
    """Owns the engine thread. All engine calls happen on that thread."""

    def __init__(self, engine: EngineProtocol, idle_wait: float = 0.05) -> None:
        self.engine = engine
        self.idle_wait = idle_wait
        self._inbox: list[tuple[str, Any]] = []
        self._cv = threading.Condition()
        self._queues: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._stop = False
        self._thread: threading.Thread | None = None
        self.num_aborts = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="zsgl-engine", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # ------------------------------------------------------------------ caller side

    def submit(self, req: GenerateRequest) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        with self._cv:
            self._queues[req.rid] = (asyncio.get_running_loop(), q)
            self._inbox.append(("add", req))
            self._cv.notify()
        return q

    def abort(self, rid: str) -> None:
        with self._cv:
            if rid not in self._queues:
                return
            self._queues.pop(rid, None)
            self._inbox.append(("abort", rid))
            self._cv.notify()

    # ------------------------------------------------------------------ engine thread

    def _deliver(self, rid: str, item: StepOutput | _Error, last: bool) -> None:
        with self._cv:
            target = self._queues.get(rid)
            if target is not None and last:
                self._queues.pop(rid, None)
        if target is not None:
            loop, q = target
            loop.call_soon_threadsafe(q.put_nowait, item)

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._stop and not self._inbox and not self.engine.has_unfinished():
                    self._cv.wait(self.idle_wait)
                if self._stop:
                    return
                inbox, self._inbox = self._inbox, []
            for op, arg in inbox:
                try:
                    if op == "add":
                        self.engine.add_request(arg)
                    else:
                        self.engine.abort(arg)
                        self.num_aborts += 1
                except Exception as e:  # bad request: report to its caller only
                    if op == "add":
                        self._deliver(arg.rid, _Error(str(e)), last=True)
                    else:
                        logger.exception("abort failed")
            if self.engine.has_unfinished():
                try:
                    outs = self.engine.step()
                except Exception:
                    logger.exception("engine step failed")
                    raise
                for o in outs:
                    self._deliver(o.rid, o, last=o.finished)


class IncrementalDetokenizer:
    """Turns a growing token list into text deltas, holding back incomplete UTF-8."""

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.text = ""

    def add(self, token_id: int) -> str:
        if token_id >= 0:
            self.ids.append(token_id)
        full = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if full.endswith("�"):
            return ""
        delta = full[len(self.text) :] if full.startswith(self.text) else full
        self.text = full
        return delta


@dataclass
class _Params:
    max_new_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    ignore_eos: bool = False
    stop_token_ids: list[int] = field(default_factory=list)
    stop: list[str] = field(default_factory=list)


def _stop_cut(text: str, stops: list[str], start: int) -> int | None:
    """Index where the earliest stop string begins (searching from ``start`` minus overlap)."""
    hits = [i for st in stops if (i := text.find(st, max(0, start - len(st) + 1))) >= 0]
    return min(hits) if hits else None


def _stop_holdback(text: str, stops: list[str]) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of a stop string."""
    best = 0
    for st in stops:
        for k in range(min(len(st) - 1, len(text)), best, -1):
            if text.endswith(st[:k]):
                best = k
                break
    return best


def _sampling_from_dict(d: dict | None) -> _Params:
    d = dict(d or {})
    stop = d.pop("stop", None) or []
    stop = [stop] if isinstance(stop, str) else list(stop)
    known = {
        k: d[k]
        for k in ("max_new_tokens", "temperature", "top_p", "top_k", "ignore_eos", "stop_token_ids")
        if k in d and d[k] is not None
    }
    return _Params(stop=stop, **known)


def create_app(engine: EngineProtocol, tokenizer, model_name: str = "zsgl"):
    """Build the FastAPI app. ``tokenizer`` needs ``encode``, ``decode`` and
    ``apply_chat_template`` (HF tokenizer API)."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    from zsgl.entrypoints.openai import protocol as P

    loop_ = EngineLoop(engine)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        loop_.start()
        try:
            yield
        finally:
            loop_.shutdown()

    app = FastAPI(title="zsgl", lifespan=lifespan)
    app.state.engine_loop = loop_

    def _error(msg: str, status: int = 400):
        return JSONResponse(
            {"error": {"message": msg, "type": "invalid_request_error"}}, status_code=status
        )

    async def _run(
        input_ids: list[int], p: _Params, request: Request
    ) -> AsyncIterator[tuple[str, int | None, str | None]]:
        """Yields (text_delta, token_id, finish_reason); aborts the request on cancellation."""
        rid = uuid.uuid4().hex
        greq = GenerateRequest(
            rid=rid,
            input_ids=input_ids,
            max_new_tokens=p.max_new_tokens,
            temperature=p.temperature,
            top_k=p.top_k,
            top_p=p.top_p,
            ignore_eos=p.ignore_eos,
            stop_token_ids=list(p.stop_token_ids),
        )
        q = loop_.submit(greq)
        detok = IncrementalDetokenizer(tokenizer)
        sent = 0  # characters of detok.text already yielded
        done = False
        try:
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        return
                    continue
                if isinstance(item, _Error):
                    done = True
                    raise ValueError(item.message)
                detok.add(item.token_id)
                text = detok.text
                if item.finished:
                    done = True
                cut = _stop_cut(text, p.stop, sent)
                if cut is not None:  # a stop string appeared: emit up to it and finish
                    yield text[sent:cut], item.token_id, "stop"
                    return
                # hold back a tail that may still grow into a stop string
                upto = len(text) if item.finished else len(text) - _stop_holdback(text, p.stop)
                yield text[sent:upto], item.token_id, item.finish_reason
                sent = max(sent, upto)
                if item.finished:
                    return
        finally:
            if not done:
                loop_.abort(rid)

    def _encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return P.ModelList(data=[P.ModelCard(id=model_name)]).model_dump()

    @app.post("/generate")
    async def generate(request: Request):
        body = await request.json()
        ids = body.get("input_ids") or (_encode(body["text"]) if body.get("text") else [])
        if not ids:
            return _error("either a non-empty 'text' or 'input_ids' is required")
        p = _sampling_from_dict(body.get("sampling_params"))
        if body.get("stream"):

            async def sse():
                text, out_ids = "", []
                try:
                    async for delta, tok, reason in _run(ids, p, request):  # noqa: B007 (last value used)
                        text += delta
                        if tok is not None and tok >= 0:
                            out_ids.append(tok)
                        meta = {
                            "finish_reason": reason,
                            "prompt_tokens": len(ids),
                            "completion_tokens": len(out_ids),
                        }
                        yield f"data: {json.dumps({'text': text, 'output_ids': out_ids, 'meta_info': meta})}\n\n"
                except ValueError as e:
                    yield f"data: {json.dumps({'error': str(e)})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")
        text, out_ids, reason = "", [], None
        try:
            async for delta, tok, reason in _run(ids, p, request):  # noqa: B007 (last value used)
                text += delta
                if tok is not None and tok >= 0:
                    out_ids.append(tok)
        except ValueError as e:
            return _error(str(e))
        return {
            "text": text,
            "output_ids": out_ids,
            "meta_info": {
                "finish_reason": reason,
                "prompt_tokens": len(ids),
                "completion_tokens": len(out_ids),
            },
        }

    def _params_from_openai(req: P._SamplingFields) -> _Params:
        max_tokens = req.max_completion_tokens or req.max_tokens or 128
        return _Params(
            max_new_tokens=max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            ignore_eos=req.ignore_eos,
            stop_token_ids=list(req.stop_token_ids or []),
            stop=req.stop_list(),
        )

    async def _openai(ids: list[int], req: P._SamplingFields, request: Request, chat: bool):
        if not ids:
            return _error("empty prompt")
        if req.n != 1:
            return _error("only n=1 is supported")
        p = _params_from_openai(req)
        name = req.model or model_name
        if req.stream:
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex

            async def sse():
                if chat:
                    first = P.ChatCompletionStreamResponse(
                        id=rid,
                        model=name,
                        choices=[
                            P.ChatCompletionStreamChoice(delta=P.DeltaMessage(role="assistant"))
                        ],
                    )
                    yield f"data: {first.model_dump_json()}\n\n"
                try:
                    async for delta, _tok, reason in _run(ids, p, request):
                        if not delta and reason is None:
                            continue
                        if chat:
                            chunk = P.ChatCompletionStreamResponse(
                                id=rid,
                                model=name,
                                choices=[
                                    P.ChatCompletionStreamChoice(
                                        delta=P.DeltaMessage(content=delta), finish_reason=reason
                                    )
                                ],
                            )
                        else:
                            chunk = P.CompletionResponse(
                                id=rid,
                                model=name,
                                choices=[
                                    P.CompletionResponseChoice(text=delta, finish_reason=reason)
                                ],
                            )
                        yield f"data: {chunk.model_dump_json()}\n\n"
                except ValueError as e:
                    yield f"data: {json.dumps({'error': {'message': str(e)}})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")
        text, n_out, reason = "", 0, None
        try:
            async for delta, tok, reason in _run(ids, p, request):  # noqa: B007 (last value used)
                text += delta
                n_out += int(tok is not None and tok >= 0)
        except ValueError as e:
            return _error(str(e))
        usage = P.UsageInfo(
            prompt_tokens=len(ids), completion_tokens=n_out, total_tokens=len(ids) + n_out
        )
        if chat:
            return P.ChatCompletionResponse(
                model=name,
                usage=usage,
                choices=[
                    P.ChatCompletionResponseChoice(
                        message=P.ChatMessage(role="assistant", content=text), finish_reason=reason
                    )
                ],
            ).model_dump()
        return P.CompletionResponse(
            model=name,
            usage=usage,
            choices=[P.CompletionResponseChoice(text=text, finish_reason=reason)],
        ).model_dump()

    @app.post("/v1/chat/completions")
    async def chat_completions(req: P.ChatCompletionRequest, request: Request):
        msgs = [m.model_dump() for m in req.messages]
        ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if isinstance(ids, dict):  # some tokenizers return a BatchEncoding
            ids = ids["input_ids"]
        return await _openai(list(ids), req, request, chat=True)

    @app.post("/v1/completions")
    async def completions(req: P.CompletionRequest, request: Request):
        ids = req.prompt if isinstance(req.prompt, list) else _encode(req.prompt)
        return await _openai(list(ids), req, request, chat=False)

    return app


def launch_server(server_args) -> None:
    """``python -m zsgl``: load tokenizer + engine and serve with uvicorn."""
    import os

    import uvicorn
    from transformers import AutoTokenizer

    from zsgl.entrypoints.engine import build_engine

    path = os.path.expanduser(server_args.tokenizer_path or server_args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    server_args.model_path = os.path.expanduser(server_args.model_path)
    engine = build_engine(server_args)
    name = server_args.served_model_name or os.path.basename(server_args.model_path.rstrip("/"))
    app = create_app(engine, tokenizer, name)
    uvicorn.run(app, host=server_args.host, port=server_args.port, log_level="info")
