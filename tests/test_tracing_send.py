"""send_traces: OTLP/HTTP delivery, batching, stored cursor, overlap lock."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

import logpose
from logpose import Agent, LogposeError
from logpose.store import manager
from logpose.tracing import send
from logpose.tracing.send import send_traces
from logpose.tracing.spans import SpanRecord
from tests.fake_provider import FakeProvider, ScriptedTurn

T0 = 1_700_000_000 * 1_000_000_000  # ns
URL = "http://collector.test/v1/traces"


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    manager.reset_stores_for_tests()
    yield
    manager.reset_stores_for_tests()


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "t.db"
    monkeypatch.setenv("LOGPOSE_DB_PATH", str(path))
    return path


def _span(
    trace: str,
    span: str,
    *,
    parent: str | None = None,
    start: int = T0,
    session: str | None = "s",
) -> SpanRecord:
    return SpanRecord(
        trace_id=trace,
        span_id=span,
        parent_span_id=parent,
        run_id=f"run-{trace}",
        session_id=session,
        name="invoke_agent" if parent is None else "chat",
        kind=1,
        start_ns=start,
        end_ns=start + 5_000,
        status_code=0,
        status_message=None,
        attributes={},
        events=[],
    )


def _tid(n: int) -> str:
    return f"{n:032x}"


def _sid(n: int) -> str:
    return f"{n:016x}"


async def _put(*spans: SpanRecord) -> None:
    store = await manager.get_store()
    await store.write_spans(list(spans))


@dataclass
class Recorder:
    requests: list[dict[str, Any]] = field(default_factory=list)
    handler: Callable[[httpx.Request], httpx.Response] = lambda request: httpx.Response(
        200, json={}
    )

    def trace_ids(self) -> list[str]:
        return [
            span["traceId"]
            for req in self.requests
            for rs in req["body"]["resourceSpans"]
            for ss in rs["scopeSpans"]
            for span in ss["spans"]
        ]


@pytest.fixture
def rec(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()

    def handle(request: httpx.Request) -> httpx.Response:
        recorder.requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": request.headers,
                "body": json.loads(request.content),
            }
        )
        return recorder.handler(request)

    def make_client(timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handle), follow_redirects=False)

    monkeypatch.setattr(send, "_make_client", make_client)
    return recorder


async def _roots(n: int) -> None:
    for i in range(1, n + 1):
        await _put(_span(_tid(i), _sid(i), start=T0 + i))


async def test_sends_all_finished_traces_in_one_batch(db: Path, rec: Recorder) -> None:
    await _roots(3)
    result = await send_traces(URL)
    assert len(rec.requests) == 1
    assert rec.requests[0]["method"] == "POST"
    assert rec.requests[0]["url"] == URL
    assert len(rec.requests[0]["body"]["resourceSpans"]) == 3
    assert rec.trace_ids() == [_tid(1), _tid(2), _tid(3)]
    assert result.sent == 3
    assert result.caught_up is True
    assert result.skipped is False
    assert result.error is None


async def test_headers_content_type_and_user_agent(db: Path, rec: Recorder) -> None:
    await _roots(1)
    await send_traces(URL, headers={"Authorization": "Basic x", "Content-Type": "text/plain"})
    headers = rec.requests[0]["headers"]
    assert headers["authorization"] == "Basic x"
    assert headers["content-type"] == "application/json"
    assert headers["user-agent"] == f"logpose/{logpose.__version__}"


async def test_unfinished_root_not_sent(db: Path, rec: Recorder) -> None:
    await _put(_span(_tid(1), _sid(2), parent=_sid(1)))
    result = await send_traces(URL)
    assert rec.requests == []
    assert result.sent == 0
    await _put(_span(_tid(1), _sid(1)))
    result = await send_traces(URL)
    assert set(rec.trace_ids()) == {_tid(1)}
    assert result.sent == 1


async def test_batch_traces_splits_posts(db: Path, rec: Recorder) -> None:
    await _roots(5)
    await send_traces(URL, batch_traces=2)
    assert [len(r["body"]["resourceSpans"]) for r in rec.requests] == [2, 2, 1]


async def test_batch_bytes_splits_posts(db: Path, rec: Recorder) -> None:
    await _roots(3)
    await send_traces(URL, batch_traces=1)
    one = len(json.dumps(rec.requests[0]["body"], separators=(",", ":")).encode())
    rec.requests.clear()
    await send_traces(URL, name="b", batch_bytes=one + 1)
    assert [len(r["body"]["resourceSpans"]) for r in rec.requests] == [1, 1, 1]


async def test_second_call_sends_nothing_new(db: Path, rec: Recorder) -> None:
    await _roots(2)
    first = await send_traces(URL)
    rec.requests.clear()
    second = await send_traces(URL)
    assert rec.requests == []
    assert second.sent == 0
    assert second.caught_up is True
    assert second.cursor == first.cursor


async def test_cursor_committed_per_batch(db: Path, rec: Recorder) -> None:
    await _roots(3)
    store = await manager.get_store()
    roots = [seq async for seq, _ in store.read_root_spans()]
    rec.handler = lambda request: httpx.Response(401 if len(rec.requests) == 3 else 200)
    result = await send_traces(URL, batch_traces=1)
    assert result.error == "HTTP 401"
    assert result.sent == 2
    assert result.caught_up is False
    assert result.cursor == roots[1]
    rec.requests.clear()
    rec.handler = lambda request: httpx.Response(200)
    again = await send_traces(URL, batch_traces=1)
    assert rec.trace_ids() == [_tid(3)]
    assert again.cursor == roots[2]


async def test_resume_after_failure_continues_from_last_batch(db: Path, rec: Recorder) -> None:
    await _roots(3)
    rec.handler = lambda request: httpx.Response(401 if len(rec.requests) == 3 else 200)
    await send_traces(URL, batch_traces=1)
    rec.handler = lambda request: httpx.Response(200)
    await send_traces(URL, batch_traces=1)
    seen = rec.trace_ids()
    # the failed third POST is recorded too; its trace is the one re-sent
    assert seen == [_tid(1), _tid(2), _tid(3), _tid(3)]
    assert sorted(set(seen)) == [_tid(1), _tid(2), _tid(3)]


async def test_max_traces_then_next_call_continues(db: Path, rec: Recorder) -> None:
    await _roots(5)
    first = await send_traces(URL, max_traces=2)
    assert first.sent == 2
    assert first.caught_up is False
    second = await send_traces(URL, max_traces=None)
    assert second.sent == 3
    assert rec.trace_ids() == [_tid(i) for i in range(1, 6)]


async def test_overlapping_call_is_skipped(db: Path, rec: Recorder) -> None:
    await _roots(2)
    store = await manager.get_store()
    far = 2**62
    assert (await store.exporter_claim("default", "other", far, 0))[0] is True
    result = await send_traces(URL)
    assert result.skipped is True
    assert result.sent == 0
    assert result.caught_up is False
    assert rec.requests == []


async def test_names_have_separate_cursors(db: Path, rec: Recorder) -> None:
    await _roots(2)
    a = await send_traces(URL, name="a")
    b = await send_traces(URL, name="b")
    assert a.sent == 2
    assert b.sent == 2


async def test_purge_between_sends_no_repeat(db: Path, rec: Recorder) -> None:
    await _roots(2)
    await send_traces(URL)
    agent = Agent(FakeProvider([ScriptedTurn.text("x")]), model="m")
    assert await agent.purge_traces(timedelta(seconds=0)) == 2
    await agent.aclose()
    await _put(_span(_tid(9), _sid(9), start=T0 + 9))
    rec.requests.clear()
    result = await send_traces(URL)
    assert rec.trace_ids() == [_tid(9)]
    assert result.sent == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"endpoint": "ftp://x"},
        {"name": "bad name"},
        {"batch_traces": 0},
        {"batch_bytes": 0},
        {"request_timeout": 0},
        {"max_traces": 0},
        {"deadline": 0},
    ],
)
async def test_invalid_arguments_raise(db: Path, rec: Recorder, kwargs: dict[str, Any]) -> None:
    args: dict[str, Any] = {"endpoint": URL, **kwargs}
    endpoint = args.pop("endpoint")
    with pytest.raises(LogposeError):
        await send_traces(endpoint, **args)


async def test_lock_released_after_call(db: Path, rec: Recorder) -> None:
    await _roots(1)
    result = await send_traces(URL, name="n")
    store = await manager.get_store()
    claimed, cursor = await store.exporter_claim("n", "x", 2**62, 0)
    assert claimed is True
    assert cursor == result.cursor
