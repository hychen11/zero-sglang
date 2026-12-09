"""S3: HTTP server over EngineProtocol (StubEngine on CPU; the naive engine on GPU).

A real uvicorn server runs in a background thread so streaming and client disconnects
behave as in production.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
httpx = pytest.importorskip("httpx")

from tests.utils.byte_tokenizer import ByteTokenizer  # noqa: E402
from tests.utils.stub_engine import StubEngine  # noqa: E402
from zsgl.entrypoints.http_server import IncrementalDetokenizer, create_app  # noqa: E402


class RecordingStub(StubEngine):
    def __init__(self, step_delay: float = 0.0) -> None:
        super().__init__(step_delay)
        self.aborted: list[str] = []

    def abort(self, rid: str) -> None:
        self.aborted.append(rid)
        super().abort(rid)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def serve(engine, tokenizer=None, name="stub"):
    import uvicorn

    app = create_app(engine, tokenizer or ByteTokenizer(), name)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            httpx.get(url + "/health", timeout=0.2)
            break
        except httpx.HTTPError:
            time.sleep(0.05)
    try:
        yield url, app
    finally:
        server.should_exit = True
        t.join(timeout=5)


def _sse(lines):
    for line in lines:
        if line.startswith("data: "):
            data = line[len("data: ") :]
            if data == "[DONE]":
                return
            yield json.loads(data)


def test_detokenizer_holds_back_partial_utf8():
    d = IncrementalDetokenizer(ByteTokenizer())
    ids = ByteTokenizer().encode("a中b")
    deltas = [d.add(i) for i in ids]
    assert deltas == ["a", "", "", "中", "b"]


def test_health_and_models():
    with serve(StubEngine(), name="m1") as (url, _):
        assert httpx.get(url + "/health").json() == {"status": "ok"}
        assert httpx.get(url + "/v1/models").json()["data"][0]["id"] == "m1"


def test_generate_native_stream_and_non_stream():
    with serve(StubEngine()) as (url, _):
        body = {"text": "hey", "sampling_params": {"max_new_tokens": 5}}
        r = httpx.post(url + "/generate", json=body).json()
        assert r["text"] == "heyhe" and r["meta_info"]["finish_reason"] == "length"
        assert r["meta_info"]["completion_tokens"] == 5
        with httpx.stream("POST", url + "/generate", json={**body, "stream": True}) as s:
            chunks = list(_sse(s.iter_lines()))
        assert chunks[-1]["text"] == "heyhe" and len(chunks) == 5
        r = httpx.post(
            url + "/generate", json={"input_ids": [1, 2], "sampling_params": {"max_new_tokens": 3}}
        ).json()
        assert r["output_ids"] == [1, 2, 1]


class PickyStub(StubEngine):
    def add_request(self, req):
        if req.max_new_tokens > 1000:
            raise ValueError("max_new_tokens too large")
        super().add_request(req)


def test_bad_requests_are_400():
    with serve(PickyStub()) as (url, _):
        assert httpx.post(url + "/generate", json={"text": ""}).status_code == 400
        assert httpx.post(url + "/v1/completions", json={"prompt": []}).status_code == 400
        r = httpx.post(url + "/v1/completions", json={"prompt": "x", "n": 2})
        assert r.status_code == 400
        r = httpx.post(url + "/v1/completions", json={"prompt": "x", "max_tokens": 5000})
        assert r.status_code == 400 and "too large" in r.text, "engine errors reach the client"
        assert httpx.post(url + "/generate", json={"text": "fine"}).status_code == 200


def test_chat_stream_equals_non_stream_with_openai_client():
    openai = pytest.importorskip("openai")
    with serve(StubEngine()) as (url, _):
        client = openai.OpenAI(base_url=url + "/v1", api_key="x")
        msgs = [{"role": "user", "content": "hello there"}]
        full = client.chat.completions.create(model="stub", messages=msgs, max_tokens=12)
        text = full.choices[0].message.content
        assert len(text) == 12 and full.choices[0].finish_reason == "length"
        assert full.usage.completion_tokens == 12
        stream = client.chat.completions.create(
            model="stub", messages=msgs, max_tokens=12, stream=True
        )
        pieces, reasons = [], []
        for chunk in stream:
            pieces.append(chunk.choices[0].delta.content or "")
            reasons.append(chunk.choices[0].finish_reason)
        assert "".join(pieces) == text and reasons[-1] == "length"
        comp = client.completions.create(model="stub", prompt="abc", max_tokens=4)
        assert comp.choices[0].text == "abca"


def test_stop_strings():
    with serve(RecordingStub()) as (url, app):
        r = httpx.post(
            url + "/v1/completions", json={"prompt": "abcdef", "max_tokens": 20, "stop": ["de"]}
        ).json()
        assert r["choices"][0]["text"] == "abc" and r["choices"][0]["finish_reason"] == "stop"
        body = {"prompt": "abcdef", "max_tokens": 20, "stop": ["xx", "cd"], "stream": True}
        with httpx.stream("POST", url + "/v1/completions", json=body) as s:
            chunks = list(_sse(s.iter_lines()))
        assert "".join(c["choices"][0]["text"] for c in chunks) == "ab"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_concurrent_streams_do_not_mix():
    with serve(StubEngine(step_delay=0.005)) as (url, _):

        def one(i):
            prompt = f"<{i}>"
            body = {"text": prompt, "stream": True, "sampling_params": {"max_new_tokens": 30}}
            with httpx.stream("POST", url + "/generate", json=body, timeout=30) as s:
                last = list(_sse(s.iter_lines()))[-1]
            return prompt, last["text"]

        with ThreadPoolExecutor(8) as ex:
            results = list(ex.map(one, range(8)))
        for prompt, text in results:
            assert text == (prompt * 30)[:30]


def test_client_disconnect_aborts_request():
    engine = RecordingStub(step_delay=0.02)
    with serve(engine) as (url, _):
        body = {"text": "slow", "stream": True, "sampling_params": {"max_new_tokens": 10_000}}
        with httpx.stream("POST", url + "/generate", json=body, timeout=30) as s:
            for i, _line in enumerate(s.iter_lines()):
                if i >= 3:
                    break
        for _ in range(100):
            if engine.aborted:
                break
            time.sleep(0.05)
        assert len(engine.aborted) == 1
        r = httpx.post(
            url + "/generate",
            json={"text": "ok", "sampling_params": {"max_new_tokens": 2}},
            timeout=10,
        ).json()
        assert r["text"] == "ok"
        assert not engine.has_unfinished()


@pytest.mark.gpu
@pytest.mark.model
def test_naive_engine_behind_openai_api(qwen3_path):
    openai = pytest.importorskip("openai")
    from transformers import AutoTokenizer

    from zsgl.entrypoints.engine import build_engine
    from zsgl.server_args import ServerArgs

    engine = build_engine(ServerArgs(model_path=str(qwen3_path), engine="naive"))
    tok = AutoTokenizer.from_pretrained(str(qwen3_path))
    with serve(engine, tok, "qwen3") as (url, _):
        client = openai.OpenAI(base_url=url + "/v1", api_key="x")
        msgs = [{"role": "user", "content": "Say hi in one word."}]
        full = client.chat.completions.create(
            model="qwen3", messages=msgs, max_tokens=16, temperature=0
        )
        streamed = "".join(
            c.choices[0].delta.content or ""
            for c in client.chat.completions.create(
                model="qwen3", messages=msgs, max_tokens=16, temperature=0, stream=True
            )
        )
        assert full.choices[0].message.content and streamed == full.choices[0].message.content
