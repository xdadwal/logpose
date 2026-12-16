"""send_traces: OTLP/HTTP delivery, batching, stored cursor, overlap lock."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import sqlite3
import time
from collections.abc import Awaitable, Callable, Iterator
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
    handler: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]] = (
        lambda request: httpx.Response(200, json={})
    )

    def sizes(self) -> list[int]:
        return [len(r["body"]["resourceSpans"]) for r in self.requests]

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

    async def handle(request: httpx.Request) -> httpx.Response:
        recorder.requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": request.headers,
                "body": json.loads(request.content),
            }
        )
        response = recorder.handler(request)
        if inspect.isawaitable(response):
            response = await response
        return response

    def make_client(timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handle), follow_redirects=False)

    monkeypatch.setattr(send, "_make_client", make_client)
    return recorder


@dataclass
class Clock:
    now: float = 0.0
    sleeps: list[float] = field(default_factory=list)


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    c = Clock()

    async def fake_sleep(delay: float) -> None:
        c.sleeps.append(delay)
        c.now += delay

    monkeypatch.setattr(send, "_sleep", fake_sleep)
    monkeypatch.setattr(send, "_monotonic", lambda: c.now)
    return c


async def _root_seqs() -> list[int]:
    store = await manager.get_store()
    return [seq async for seq, _ in store.read_root_spans()]


def _count(request: httpx.Request) -> int:
    return len(json.loads(request.content)["resourceSpans"])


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
        {"request_timeout": None},
        {"request_timeout": "10"},
        {"deadline": float("inf")},
        {"deadline": float("nan")},
        {"drop_refused": "yes"},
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


# --- failure handling -------------------------------------------------------


def _seq_handler(*responses: Callable[[], httpx.Response]) -> Callable[..., httpx.Response]:
    it = iter(responses)
    return lambda request: next(it)()


async def test_retries_then_succeeds(db: Path, rec: Recorder, clock: Clock) -> None:
    await _roots(3)
    rec.handler = _seq_handler(
        lambda: httpx.Response(503), lambda: httpx.Response(503), lambda: httpx.Response(200)
    )
    result = await send_traces(URL)
    assert result.sent == 3
    assert result.error is None
    assert len(clock.sleeps) == 2
    assert 0.8 <= clock.sleeps[0] <= 1.2
    assert 1.6 <= clock.sleeps[1] <= 2.4


async def test_retry_after_honoured(db: Path, rec: Recorder, clock: Clock) -> None:
    await _roots(1)
    rec.handler = _seq_handler(
        lambda: httpx.Response(429, headers={"Retry-After": "7"}), lambda: httpx.Response(200)
    )
    result = await send_traces(URL)
    assert result.sent == 1
    assert clock.sleeps[0] == 7


async def test_retry_after_http_date_ignored(db: Path, rec: Recorder, clock: Clock) -> None:
    await _roots(1)
    rec.handler = _seq_handler(
        lambda: httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),
        lambda: httpx.Response(200),
    )
    result = await send_traces(URL)
    assert result.sent == 1
    assert 0.8 <= clock.sleeps[0] <= 1.2


async def test_retries_exhausted_stops_with_error(db: Path, rec: Recorder) -> None:
    await _roots(2)
    rec.handler = lambda request: httpx.Response(503, text="busy")
    result = await send_traces(URL)
    assert result.error is not None
    assert "503" in result.error
    assert result.error == "HTTP 503: busy"
    assert result.sent == 0
    assert result.cursor is None
    assert result.caught_up is False
    assert len(rec.requests) == 3


async def test_transport_error_is_retried(db: Path, rec: Recorder) -> None:
    await _roots(2)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200)

    rec.handler = handler
    result = await send_traces(URL)
    assert result.sent == 2
    assert result.error is None


async def test_transport_error_exhausted_reports_class(db: Path, rec: Recorder) -> None:
    await _roots(1)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    rec.handler = handler
    result = await send_traces(URL)
    assert result.error == "ReadTimeout"
    assert len(rec.requests) == 3


async def test_401_stops_without_retry(db: Path, rec: Recorder, clock: Clock) -> None:
    await _roots(2)
    rec.handler = lambda request: httpx.Response(401)
    result = await send_traces(URL)
    assert len(rec.requests) == 1
    assert result.error is not None
    assert "401" in result.error
    assert result.cursor is None
    assert clock.sleeps == []


async def test_error_never_contains_headers(
    db: Path, rec: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    await _roots(1)
    rec.handler = lambda request: httpx.Response(401, text="unauthorized")
    with caplog.at_level(logging.DEBUG):
        result = await send_traces(URL, headers={"Authorization": "Basic SECRET"})
    assert result.error is not None
    assert "SECRET" not in result.error
    assert caplog.records
    assert "SECRET" not in caplog.text


async def test_retried_attempts_logged_at_debug_without_headers(
    db: Path, rec: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    await _roots(1)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("refused SECRET", request=request)
        if calls == 2:
            return httpx.Response(503, text="busy SECRET")
        return httpx.Response(200)

    rec.handler = handler
    with caplog.at_level(logging.DEBUG, logger="logpose.trace"):
        result = await send_traces(URL, headers={"Authorization": "Basic SECRET"})
    assert result.sent == 1
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(debug) == 2
    assert "ConnectError" in debug[0]
    assert "HTTP 503" in debug[1]
    assert all(r.name == "logpose.trace" for r in caplog.records)
    assert "SECRET" not in caplog.text


async def test_deadline_cutting_retry_logged_at_warning(
    db: Path, rec: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    await _roots(1)
    rec.handler = lambda request: httpx.Response(503, headers={"Retry-After": "20"})
    with caplog.at_level(logging.WARNING, logger="logpose.trace"):
        result = await send_traces(URL, deadline=10)
    assert result.error == "deadline reached"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("HTTP 503" in m and "deadline" in m for m in warnings)


async def test_error_body_truncated_to_200(db: Path, rec: Recorder) -> None:
    await _roots(1)
    rec.handler = lambda request: httpx.Response(403, text="x" * 1000)
    result = await send_traces(URL)
    assert result.error == "HTTP 403: " + "x" * 200


async def test_413_splits_batch(db: Path, rec: Recorder) -> None:
    await _roots(4)
    rec.handler = lambda request: httpx.Response(413 if _count(request) > 1 else 200)
    result = await send_traces(URL)
    assert result.sent == 4
    assert rec.sizes() == [4, 2, 1, 1, 2, 1, 1]
    assert result.cursor == (await _root_seqs())[-1]
    assert result.caught_up is True


async def test_split_keeps_order_when_later_half_stops(db: Path, rec: Recorder) -> None:
    await _roots(4)

    def handler(request: httpx.Request) -> httpx.Response:
        if _count(request) > 1:
            return httpx.Response(400)
        return httpx.Response(401 if len(rec.requests) == 6 else 200)

    rec.handler = handler
    result = await send_traces(URL)
    # POSTs: [4]400 [2]400 [1]ok [1]ok [2]400 [1]401
    assert rec.sizes() == [4, 2, 1, 1, 2, 1]
    assert result.sent == 2
    assert result.cursor == (await _root_seqs())[1]
    assert result.error is not None and "401" in result.error


async def test_single_trace_400_dropped_after_accept(
    db: Path, rec: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    await _roots(3)
    rec.handler = lambda request: httpx.Response(
        400
        if json.loads(request.content)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"]
        == _tid(2)
        else 200
    )
    with caplog.at_level(logging.WARNING, logger="logpose.trace"):
        result = await send_traces(URL, batch_traces=1)
    assert result.sent == 2
    assert result.dropped == 1
    assert result.error is None
    assert result.caught_up is True
    assert result.cursor == (await _root_seqs())[2]
    assert any(_tid(2) in r.getMessage() and "400" in r.getMessage() for r in caplog.records)


async def test_refusal_after_earlier_accept_is_not_dropped_without_later_accept(
    db: Path, rec: Recorder
) -> None:
    await _roots(2)

    def handler(request: httpx.Request) -> httpx.Response:
        if _count(request) > 1:
            return httpx.Response(413)
        return httpx.Response(413 if len(rec.requests) == 3 else 200)

    rec.handler = handler
    result = await send_traces(URL)
    assert rec.sizes() == [2, 1, 1]
    assert result.sent == 1
    assert result.dropped == 0
    assert result.cursor == (await _root_seqs())[0]
    assert result.caught_up is False
    assert result.error == "HTTP 413"


async def test_all_refused_from_start_drops_nothing(db: Path, rec: Recorder) -> None:
    await _roots(3)
    rec.handler = lambda request: httpx.Response(400)
    result = await send_traces(URL)
    assert rec.sizes() == [3, 1, 2, 1, 1]
    assert result.dropped == 0
    assert result.sent == 0
    assert result.error is not None
    assert "400" in result.error
    assert result.cursor is None
    assert result.caught_up is False


def _refusing(*tids: str, status: int = 413) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen = {
            span["traceId"]
            for rs in body["resourceSpans"]
            for ss in rs["scopeSpans"]
            for span in ss["spans"]
        }
        return httpx.Response(status if seen & set(tids) else 200)

    return handler


async def test_head_of_cursor_413_dropped_once_later_trace_accepted(
    db: Path, rec: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    await _roots(3)
    rec.handler = _refusing(_tid(1))
    with caplog.at_level(logging.WARNING, logger="logpose.trace"):
        result = await send_traces(URL)
    assert rec.sizes() == [3, 1, 2]
    assert rec.trace_ids()[-2:] == [_tid(2), _tid(3)]
    assert result.sent == 2
    assert result.dropped == 1
    assert result.error is None
    assert result.caught_up is True
    assert result.cursor == (await _root_seqs())[2]
    drops = [r.getMessage() for r in caplog.records if "dropped" in r.getMessage()]
    assert len(drops) == 1
    assert _tid(1) in drops[0] and "413" in drops[0]


async def test_head_of_cursor_unencodable_dropped_once_later_trace_accepted(
    db: Path, rec: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _roots(3)
    real = send._request

    def request(spans: list[SpanRecord], version: str) -> dict[str, Any]:
        if spans[0].trace_id == _tid(1):
            raise ValueError("cannot encode")
        return real(spans, version)

    monkeypatch.setattr(send, "_request", request)
    result = await send_traces(URL)
    assert rec.trace_ids() == [_tid(2), _tid(3)]
    assert result.sent == 2
    assert result.dropped == 1
    assert result.error is None
    assert result.caught_up is True
    assert result.cursor == (await _root_seqs())[2]


async def test_ten_refusals_in_a_row_stop_without_dropping(db: Path, rec: Recorder) -> None:
    await _roots(60)
    rec.handler = lambda request: httpx.Response(200 if len(rec.requests) == 1 else 400)
    result = await send_traces(URL, batch_traces=10)
    assert result.sent == 10
    assert result.dropped == 0
    assert result.error is not None and "400" in result.error
    assert result.caught_up is False
    assert result.cursor == (await _root_seqs())[9]
    assert len(rec.requests) == 20


async def test_refused_last_trace_kept_until_a_later_trace_is_accepted(
    db: Path, rec: Recorder
) -> None:
    await _roots(3)
    rec.handler = _refusing(_tid(3), status=400)
    first = await send_traces(URL)
    seqs = await _root_seqs()
    assert first.sent == 2
    assert first.dropped == 0
    assert first.cursor == seqs[1]
    assert first.caught_up is False
    await _put(_span(_tid(4), _sid(4), start=T0 + 4))
    second = await send_traces(URL)
    assert second.sent == 1
    assert second.dropped == 1
    assert second.error is None
    assert second.caught_up is True
    assert second.cursor == (await _root_seqs())[3]


async def test_pending_refusal_not_dropped_when_call_stops_for_other_reason(
    db: Path, rec: Recorder
) -> None:
    await _roots(3)

    def handler(request: httpx.Request) -> httpx.Response:
        tids = {s["traceId"] for s in _spans_of(request)}
        if _tid(1) in tids:
            return httpx.Response(413)
        return httpx.Response(401)

    rec.handler = handler
    result = await send_traces(URL, batch_traces=1)
    assert result.dropped == 0
    assert result.error == "HTTP 401"
    assert result.cursor is None


async def test_max_traces_does_not_count_held_back_refusals(db: Path, rec: Recorder) -> None:
    await _roots(3)
    rec.handler = _refusing(_tid(1))
    result = await send_traces(URL, batch_traces=1, max_traces=1)
    assert result.dropped == 1
    assert result.sent == 1
    assert result.cursor == (await _root_seqs())[1]
    assert result.error is None
    assert len(rec.requests) == 2


async def test_drop_refused_drops_without_a_later_accept(db: Path, rec: Recorder) -> None:
    await _roots(12)
    rec.handler = lambda request: httpx.Response(413)
    result = await send_traces(URL, batch_traces=1, drop_refused=True)
    assert result.sent == 0
    assert result.dropped == 12
    assert result.error is None
    assert result.caught_up is True
    assert result.cursor == (await _root_seqs())[-1]


async def test_drop_refused_keeps_sending_after_a_drop(db: Path, rec: Recorder) -> None:
    await _roots(3)
    rec.handler = _refusing(_tid(2), status=400)
    result = await send_traces(URL, drop_refused=True)
    assert result.sent == 2
    assert result.dropped == 1
    assert result.error is None
    assert result.cursor == (await _root_seqs())[-1]


async def test_drop_refused_off_by_default_holds_back(db: Path, rec: Recorder) -> None:
    await _roots(2)
    rec.handler = lambda request: httpx.Response(413)
    result = await send_traces(URL, batch_traces=1)
    assert result.dropped == 0
    assert result.cursor is None


def _spans_of(request: httpx.Request) -> list[dict[str, Any]]:
    body = json.loads(request.content)
    return [span for rs in body["resourceSpans"] for ss in rs["scopeSpans"] for span in ss["spans"]]


# --- store errors, endpoint checks, request bound, cancellation --------------


async def test_store_error_mid_call_returns_partial_result(
    db: Path, rec: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _roots(3)
    store = await manager.get_store()
    real_advance = store.exporter_advance
    calls = 0

    async def flaky(name: str, token: str, seq: int, expires: int) -> bool:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise sqlite3.OperationalError("database is locked")
        return await real_advance(name, token, seq, expires)

    released: list[str] = []
    real_release = store.exporter_release

    async def release(name: str, token: str) -> None:
        released.append(name)
        await real_release(name, token)

    monkeypatch.setattr(store, "exporter_advance", flaky)
    monkeypatch.setattr(store, "exporter_release", release)
    result = await send_traces(URL, batch_traces=1)
    assert result.error == "store error: OperationalError"
    assert result.sent == 1
    assert result.cursor == (await _root_seqs())[0]
    assert result.caught_up is False
    assert released == ["default"]


async def test_store_error_on_claim_returns_result(
    db: Path, rec: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _roots(1)
    store = await manager.get_store()

    async def boom(*args: Any) -> tuple[bool, int | None]:
        raise LogposeError("store closed")

    monkeypatch.setattr(store, "exporter_claim", boom)
    result = await send_traces(URL)
    assert result.error == "store error: LogposeError"
    assert result.skipped is False
    assert result.sent == 0
    assert rec.requests == []


async def test_store_error_while_reading_returns_result(
    db: Path, rec: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _roots(1)
    store = await manager.get_store()

    def boom(**kwargs: Any) -> Any:
        raise sqlite3.DatabaseError("malformed")

    monkeypatch.setattr(store, "read_root_spans", boom)
    result = await send_traces(URL)
    assert result.error == "store error: DatabaseError"
    assert rec.requests == []


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://user:hunter2@collector.test/v1/traces",
        "https://hunter2@collector.test/v1/traces",
        "http://:SECRET@collector.test/v1/traces",
    ],
)
async def test_endpoint_with_userinfo_rejected(db: Path, rec: Recorder, endpoint: str) -> None:
    with pytest.raises(LogposeError, match="headers=") as info:
        await send_traces(endpoint)
    assert "hunter2" not in str(info.value)
    assert "SECRET" not in str(info.value)
    assert rec.requests == []


async def test_endpoint_scheme_case_insensitive(db: Path, rec: Recorder) -> None:
    await _roots(1)
    result = await send_traces("HTTP://collector.test/v1/traces")
    assert result.sent == 1


async def test_slow_request_bounded_by_request_timeout(db: Path, rec: Recorder) -> None:
    await _roots(1)

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200)

    rec.handler = slow
    started = time.monotonic()
    result = await send_traces(URL, request_timeout=0.05)
    assert time.monotonic() - started < 2
    assert result.error == "TimeoutError"
    assert len(rec.requests) == 3
    assert result.sent == 0


async def test_slow_request_bounded_by_deadline(db: Path, rec: Recorder) -> None:
    await _roots(1)

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200)

    rec.handler = slow
    started = time.monotonic()
    result = await send_traces(URL, request_timeout=30, deadline=0.05)
    assert time.monotonic() - started < 2
    assert result.sent == 0
    assert result.error == "deadline reached"
    assert len(rec.requests) == 1


async def test_cancelled_send_releases_lock(db: Path, rec: Recorder) -> None:
    await _roots(1)
    started = asyncio.Event()

    async def hang(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(30)
        return httpx.Response(200)

    rec.handler = hang
    task = asyncio.create_task(send_traces(URL, name="n"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    store = await manager.get_store()
    assert (await store.exporter_claim("n", "new", 2**62, 0))[0] is True


async def test_cancel_during_claim_releases_lock(
    db: Path, rec: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _roots(1)
    store = await manager.get_store()
    real_claim = store.exporter_claim

    async def claim_then_cancelled(*args: Any) -> tuple[bool, int | None]:
        # The claim commits, then the cancellation reaches the caller.
        await real_claim(*args)
        raise asyncio.CancelledError

    monkeypatch.setattr(store, "exporter_claim", claim_then_cancelled)
    with pytest.raises(asyncio.CancelledError):
        await send_traces(URL, name="n")
    assert rec.requests == []
    assert (await real_claim("n", "new", 2**62, 0))[0] is True


# --- lock expiry and renewal, as send_traces writes them --------------------


@dataclass
class WallClock:
    ms: int = 1_000_000


@pytest.fixture
def wall(monkeypatch: pytest.MonkeyPatch) -> WallClock:
    w = WallClock()
    monkeypatch.setattr(send, "_now_ms", lambda: w.ms)
    return w


def _lock_expiry(db: Path, name: str = "default") -> int | None:
    with sqlite3.connect(db) as conn:
        row = conn.execute(
            "SELECT lock_expires_at FROM logpose_exporters WHERE name = ?", (name,)
        ).fetchone()
    return None if row is None else row[0]


@pytest.mark.parametrize(
    ("kwargs", "ttl_ms"),
    [
        ({}, 70_000),
        ({"deadline": 120, "request_timeout": 5}, 125_000),
        ({"deadline": 10}, 70_000),
        ({"deadline": None}, 610_000),
        ({"deadline": None, "request_timeout": 900}, 1_500_000),
    ],
)
async def test_lock_ttl_written_by_send(
    db: Path, rec: Recorder, wall: WallClock, kwargs: dict[str, Any], ttl_ms: int
) -> None:
    await _roots(1)
    seen: list[int | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(_lock_expiry(db))
        return httpx.Response(200)

    rec.handler = handler
    await send_traces(URL, **kwargs)
    assert seen == [wall.ms + ttl_ms]
    assert _lock_expiry(db) is None


async def test_lock_renewed_before_each_attempt(db: Path, rec: Recorder, wall: WallClock) -> None:
    await _roots(1)
    seen: list[int | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(_lock_expiry(db))
        wall.ms += 50_000
        return httpx.Response(503 if len(seen) == 1 else 200)

    rec.handler = handler
    result = await send_traces(URL)
    assert result.sent == 1
    assert seen == [1_000_000 + 70_000, 1_050_000 + 70_000]


@pytest.mark.parametrize(("later_ms", "skipped"), [(70_000, True), (70_001, False)])
async def test_concurrent_call_skipped_until_lock_expires(
    db: Path, rec: Recorder, wall: WallClock, later_ms: int, skipped: bool
) -> None:
    await _roots(1)
    inner: list[send.SendResult] = []
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            wall.ms += later_ms
            inner.append(await send_traces(URL))
        return httpx.Response(200)

    rec.handler = handler
    outer = await send_traces(URL)
    assert inner[0].skipped is skipped
    if skipped:
        assert outer.sent == 1
    else:
        assert outer.error == "lock lost"


def test_real_client_does_not_follow_redirects() -> None:
    client = send._make_client(7.0)
    try:
        assert client.follow_redirects is False
        assert client.timeout == httpx.Timeout(7.0)
    finally:
        asyncio.run(client.aclose())


async def test_partial_success_counts_and_advances(
    db: Path, rec: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    await _roots(2)
    rec.handler = lambda request: httpx.Response(
        200, json={"partialSuccess": {"rejectedSpans": "3", "errorMessage": "bad attr"}}
    )
    with caplog.at_level(logging.WARNING, logger="logpose.trace"):
        result = await send_traces(URL)
    assert result.rejected_spans == 3
    assert result.sent == 2
    assert result.cursor == (await _root_seqs())[-1]
    assert sum("bad attr" in r.getMessage() for r in caplog.records) == 1


async def test_partial_success_overflow_ignored(db: Path, rec: Recorder) -> None:
    await _roots(1)
    rec.handler = lambda request: httpx.Response(
        200,
        content=b'{"partialSuccess": {"rejectedSpans": 1e999}}',
        headers={"Content-Type": "application/json"},
    )
    result = await send_traces(URL)
    assert result.sent == 1
    assert result.rejected_spans == 0
    assert result.error is None


async def test_partial_success_zero_is_not_logged(
    db: Path, rec: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    await _roots(1)
    rec.handler = lambda request: httpx.Response(200, json={"partialSuccess": {}})
    with caplog.at_level(logging.WARNING, logger="logpose.trace"):
        result = await send_traces(URL)
    assert result.rejected_spans == 0
    assert caplog.records == []


async def test_redirect_not_followed(db: Path, rec: Recorder) -> None:
    await _roots(1)
    rec.handler = lambda request: httpx.Response(
        307, headers={"Location": "http://elsewhere.test/v1/traces"}
    )
    result = await send_traces(URL)
    assert all(r["url"] == URL for r in rec.requests)
    assert len(rec.requests) == 3
    assert result.error is not None
    assert "307" in result.error


async def test_deadline_stops_cleanly(db: Path, rec: Recorder, clock: Clock) -> None:
    await _roots(5)

    def handler(request: httpx.Request) -> httpx.Response:
        clock.now += 3
        return httpx.Response(200)

    rec.handler = handler
    result = await send_traces(URL, deadline=5, batch_traces=1)
    assert result.sent == 2
    assert result.error == "deadline reached"
    assert result.caught_up is False
    assert result.cursor == (await _root_seqs())[1]


async def test_sleep_never_crosses_deadline(db: Path, rec: Recorder, clock: Clock) -> None:
    await _roots(1)
    rec.handler = lambda request: httpx.Response(503, headers={"Retry-After": "20"})
    result = await send_traces(URL, deadline=10)
    assert result.error == "deadline reached"
    assert clock.sleeps == []
    assert len(rec.requests) == 1


async def test_lost_lock_does_not_move_cursor(db: Path, rec: Recorder) -> None:
    await _roots(3)
    store = await manager.get_store()

    async def handler(request: httpx.Request) -> httpx.Response:
        if len(rec.requests) == 2:
            await store._write(  # type: ignore[attr-defined]
                [("UPDATE logpose_exporters SET lock_token = 'thief' WHERE name = 'default'", ())]
            )
        return httpx.Response(200)

    rec.handler = handler
    result = await send_traces(URL, batch_traces=1)
    first = (await _root_seqs())[0]
    assert result.error == "lock lost"
    assert result.sent == 1
    assert result.cursor == first
    claimed, stored = await store.exporter_claim("default", "x", 2**62, 2**62)
    assert stored == first


async def test_lock_released_after_failure(db: Path, rec: Recorder) -> None:
    await _roots(1)
    rec.handler = lambda request: httpx.Response(401)
    result = await send_traces(URL, name="n")
    assert result.error is not None
    store = await manager.get_store()
    claimed, _ = await store.exporter_claim("n", "new", 2**62, 0)
    assert claimed is True


async def test_trace_larger_than_batch_bytes_still_sent(db: Path, rec: Recorder) -> None:
    await _roots(3)
    result = await send_traces(URL, batch_bytes=1)
    assert rec.sizes() == [1, 1, 1]
    assert rec.trace_ids() == [_tid(1), _tid(2), _tid(3)]
    assert result.sent == 3
    assert result.caught_up is True


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"endpoint": "http://collector.test:abc/v1/traces"}, "InvalidURL"),
        ({"endpoint": "http://[::1/v1/traces"}, "InvalidURL"),
        ({"headers": {"Authorization": "Basic \u2603SECRET"}}, "UnicodeEncodeError"),
    ],
)
async def test_request_build_errors_reported_not_raised(
    db: Path, rec: Recorder, clock: Clock, kwargs: dict[str, Any], expected: str
) -> None:
    await _roots(1)
    args: dict[str, Any] = {"endpoint": URL, **kwargs}
    endpoint = args.pop("endpoint")
    result = await send_traces(endpoint, **args)
    assert result.error == expected
    assert result.sent == 0
    assert clock.sleeps == []
    assert "SECRET" not in result.error


async def test_release_failure_is_logged_not_raised(
    db: Path, rec: Recorder, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    await _roots(1)
    store = await manager.get_store()

    async def boom(name: str, token: str) -> None:
        raise RuntimeError("release failed")

    monkeypatch.setattr(store, "exporter_release", boom)
    with caplog.at_level(logging.WARNING, logger="logpose.trace"):
        result = await send_traces(URL)
    assert result.sent == 1
    records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(records) == 1
    assert records[0].name == "logpose.trace"
    assert "release failed" not in records[0].getMessage()


async def test_release_failure_does_not_mask_exception(
    db: Path, rec: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _roots(1)
    store = await manager.get_store()

    async def boom(name: str, token: str) -> None:
        raise RuntimeError("release failed")

    def bad_client(timeout: float) -> httpx.AsyncClient:
        raise KeyError("in flight")

    monkeypatch.setattr(store, "exporter_release", boom)
    monkeypatch.setattr(send, "_make_client", bad_client)
    with pytest.raises(KeyError, match="in flight"):
        await send_traces(URL)


async def test_caught_up_when_max_traces_hits_end_exactly(db: Path, rec: Recorder) -> None:
    await _roots(3)
    result = await send_traces(URL, max_traces=3)
    assert result.sent == 3
    assert result.caught_up is True
    more = await send_traces(URL, name="b", max_traces=2)
    assert more.caught_up is False


async def test_unencodable_trace_dropped_after_accept(
    db: Path, rec: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _roots(3)
    real = send._request

    def request(spans: list[SpanRecord], version: str) -> dict[str, Any]:
        if spans[0].trace_id == _tid(2):
            raise ValueError("cannot encode")
        return real(spans, version)

    monkeypatch.setattr(send, "_request", request)
    result = await send_traces(URL)
    assert rec.trace_ids() == [_tid(1), _tid(3)]
    assert result.sent == 2
    assert result.dropped == 1
    assert result.error is None
    assert result.cursor == (await _root_seqs())[2]


async def test_unencodable_first_trace_stops(
    db: Path, rec: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _roots(2)

    def request(spans: list[SpanRecord], version: str) -> dict[str, Any]:
        raise ValueError("cannot encode")

    monkeypatch.setattr(send, "_request", request)
    result = await send_traces(URL)
    assert rec.requests == []
    assert result.dropped == 0
    assert result.error is not None
    assert result.cursor is None


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (200, "ok"),
        (204, "ok"),
        (301, "retry"),
        (307, "retry"),
        (400, "split"),
        (401, "stop"),
        (403, "stop"),
        (404, "stop"),
        (408, "retry"),
        (413, "split"),
        (422, "stop"),
        (429, "retry"),
        (500, "retry"),
        (503, "retry"),
        (599, "retry"),
    ],
)
def test_classify(status: int, kind: str) -> None:
    assert send._classify(status) == kind
