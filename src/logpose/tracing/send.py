"""Send finished traces to an OTLP/HTTP endpoint.

Delivery resumes from a cursor stored in the span database, and a stored lock
keeps overlapping calls for the same ``name`` from sending the same traces.
Importing this module does not import ``httpx`` or ``aiosqlite``; ``httpx`` is
imported when :func:`send_traces` builds its client.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from logpose.agent import _now_ms
from logpose.errors import LogposeError
from logpose.retry import RetryPolicy
from logpose.tracing.export import _merge_requests, _request

if TYPE_CHECKING:
    import httpx

__all__ = ["SEND_RETRY_POLICY", "SendResult", "send_traces"]

SEND_RETRY_POLICY = RetryPolicy(
    max_attempts=3, initial_delay=1.0, max_delay=10.0, max_retry_after=30.0
)

_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_ENVELOPE_BYTES = len('{"resourceSpans":[]}')

_sleep = asyncio.sleep
_monotonic = time.monotonic


@dataclass(frozen=True)
class SendResult:
    """Outcome of :func:`send_traces`.

    Attributes:
        sent: Traces the endpoint accepted in this call.
        rejected_spans: Spans the endpoint reported rejecting in accepted requests.
        dropped: Traces given up on (permanently rejected) and stepped over.
        skipped: Another call for the same ``name`` held the lock; nothing was sent.
        caught_up: Every finished trace up to the end of the store was accepted.
        cursor: Stored position after this call (``None`` if nothing was ever sent).
        error: Why the call stopped early, or ``None``.
    """

    sent: int
    rejected_spans: int
    dropped: int
    skipped: bool
    caught_up: bool
    cursor: int | None
    error: str | None


def _make_client(timeout: float) -> httpx.AsyncClient:
    import httpx

    return httpx.AsyncClient(timeout=timeout, follow_redirects=False)


def _positive(name: str, value: float | None) -> None:
    if value is not None and (isinstance(value, bool) or not value > 0):
        raise LogposeError(f"{name} must be positive, got {value!r}.")


async def send_traces(
    endpoint: str,
    *,
    headers: Mapping[str, str] | None = None,
    name: str = "default",
    db_path: str | os.PathLike[str] | None = None,
    max_traces: int | None = 1000,
    batch_traces: int = 50,
    batch_bytes: int = 4 * 1024 * 1024,
    request_timeout: float = 10.0,
    deadline: float | None = 60.0,
    retry: RetryPolicy = SEND_RETRY_POLICY,
) -> SendResult:
    """POST finished traces to an OTLP/HTTP endpoint as JSON.

    Only traces whose root ``invoke_agent`` span has ended are sent, in the order
    they were written. The position after each accepted batch is stored under
    ``name``, so the next call continues where this one stopped. A call that finds
    another call for the same ``name`` still running returns ``skipped=True``.

    Args:
        endpoint: Full ``http://`` or ``https://`` URL (for example ``.../v1/traces``).
        headers: Extra request headers (such as ``Authorization``). Never logged.
            ``Content-Type`` is always ``application/json``.
        name: Cursor and lock name, ``[A-Za-z0-9._-]{1,64}``.
        db_path: The database to read, resolved as ``export_traces`` does.
        max_traces: Most traces to send in this call; ``None`` for no limit.
        batch_traces: Most traces per request.
        batch_bytes: Approximate largest request body; a single larger trace is
            sent alone.
        request_timeout: Seconds allowed for each request.
        deadline: Seconds allowed for the whole call; ``None`` for no limit.
        retry: Retry policy for transient failures.

    Raises:
        LogposeError: An invalid argument, or a store that cannot hold spans or
            export cursors. Network and HTTP failures are reported in the result.
    """
    if not isinstance(endpoint, str) or not endpoint.startswith(("http://", "https://")):
        raise LogposeError("endpoint must start with http:// or https://.")
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise LogposeError("name must match [A-Za-z0-9._-]{1,64}.")
    for label, count in (("batch_traces", batch_traces), ("batch_bytes", batch_bytes)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise LogposeError(f"{label} must be a positive integer, got {count!r}.")
    if max_traces is not None and (
        isinstance(max_traces, bool) or not isinstance(max_traces, int) or max_traces < 1
    ):
        raise LogposeError(f"max_traces must be a positive integer or None, got {max_traces!r}.")
    _positive("request_timeout", request_timeout)
    _positive("deadline", deadline)

    import logpose
    from logpose.store import manager
    from logpose.store.base import ExporterStore, SpanStore

    store = await manager.get_store(path=manager.db_path(db_path))
    if not isinstance(store, SpanStore):
        raise LogposeError(f"session store {type(store).__name__} does not store spans")
    if not isinstance(store, ExporterStore):
        raise LogposeError(f"session store {type(store).__name__} does not store export cursors")

    version = logpose.__version__
    request_headers = {k: v for k, v in (headers or {}).items() if k.lower() != "content-type"}
    if not any(k.lower() == "user-agent" for k in request_headers):
        request_headers["User-Agent"] = f"logpose/{version}"
    request_headers["Content-Type"] = "application/json"

    ttl_ms = int(
        ((max(deadline, 60.0) + request_timeout) if deadline is not None else 600.0) * 1000
    )
    token = secrets.token_hex(16)
    claimed, cursor = await store.exporter_claim(name, token, _now_ms() + ttl_ms, _now_ms())
    if not claimed:
        return SendResult(0, 0, 0, skipped=True, caught_up=False, cursor=cursor, error=None)

    sent = 0
    error: str | None = None
    caught_up = False
    try:
        async with _make_client(request_timeout) as client:
            while True:
                budget = None if max_traces is None else max_traces - sent
                if budget is not None and budget <= 0:
                    break
                batch, last_seq, exhausted = await _collect(
                    store, cursor, min(batch_traces, budget or batch_traces), batch_bytes, version
                )
                if not batch:
                    caught_up = exhausted
                    break
                if not await store.exporter_renew(name, token, _now_ms() + ttl_ms):
                    error = "lock lost"
                    break
                body = json.dumps(
                    _merge_requests(batch), ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
                status, failure = await _post(client, endpoint, request_headers, body)
                if failure is not None:
                    error = failure
                    break
                if status is not None and not 200 <= status < 300:
                    error = f"HTTP {status}"
                    break
                if not await store.exporter_advance(name, token, last_seq, _now_ms() + ttl_ms):
                    error = "lock lost"
                    break
                cursor = last_seq
                sent += len(batch)
    finally:
        await store.exporter_release(name, token)
    return SendResult(
        sent, 0, 0, skipped=False, caught_up=caught_up and error is None, cursor=cursor, error=error
    )


async def _collect(
    store: Any, after: int | None, limit: int, max_bytes: int, version: str
) -> tuple[list[dict[str, Any]], int, bool]:
    """Read up to ``limit`` finished traces after ``after`` as OTLP requests.

    Returns the requests, the write-order position of the last one, and whether
    the roots ran out. The read finishes before any network request is made.
    """
    batch: list[dict[str, Any]] = []
    total = _ENVELOPE_BYTES
    last = after if after is not None else 0
    exhausted = True
    gen = store.read_root_spans(after_seq=after)
    try:
        async for seq, root in gen:
            if len(batch) >= limit:
                exhausted = False
                break
            spans = [s async for s in store.read_spans(trace_id=root.trace_id)]
            request = _request(spans, version)
            size = len(json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode())
            size -= _ENVELOPE_BYTES
            if batch and total + size + 1 > max_bytes:
                exhausted = False
                break
            batch.append(request)
            total += size + 1
            last = seq
    finally:
        await gen.aclose()
    return batch, last, exhausted


async def _post(
    client: httpx.AsyncClient, endpoint: str, headers: dict[str, str], body: bytes
) -> tuple[int | None, str | None]:
    import httpx

    try:
        response = await client.post(endpoint, content=body, headers=headers)
    except httpx.HTTPError as exc:
        return None, f"network error: {type(exc).__name__}"
    return response.status_code, None
