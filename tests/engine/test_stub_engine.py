import pytest

from tests.utils.stub_engine import StubEngine
from zsgl.engine_protocol import EngineProtocol, GenerateRequest


def drain(engine: StubEngine) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    while engine.has_unfinished():
        for o in engine.step():
            out.setdefault(o.rid, []).append(o.token_id)
    return out


def test_implements_protocol():
    assert isinstance(StubEngine(), EngineProtocol)


def test_echo_and_length_finish():
    e = StubEngine()
    e.add_request(GenerateRequest("a", [5, 6], max_new_tokens=5))
    e.add_request(GenerateRequest("b", [9], max_new_tokens=2))
    first = e.step()
    assert [(o.rid, o.token_id, o.finished) for o in first] == [("a", 5, False), ("b", 9, False)]
    second = e.step()
    assert second[1].finished and second[1].finish_reason == "length"
    rest = drain(e)
    assert rest == {"a": [5, 6, 5]}


def test_stop_token():
    e = StubEngine()
    e.add_request(GenerateRequest("a", [1, 2, 3], max_new_tokens=10, stop_token_ids=[2]))
    e.step()
    (o,) = e.step()
    assert o.token_id == 2 and o.finished and o.finish_reason == "stop"
    assert not e.has_unfinished()


def test_abort_and_duplicates():
    e = StubEngine()
    e.add_request(GenerateRequest("a", [1], max_new_tokens=10))
    with pytest.raises(ValueError):
        e.add_request(GenerateRequest("a", [1]))
    e.abort("a")
    e.abort("unknown")
    assert not e.has_unfinished() and e.step() == []
