"""Send finished traces to an OTLP/HTTP endpoint.

Delivery resumes from a cursor stored in the span database, and a stored lock
keeps overlapping calls for the same ``name`` from sending the same traces.
Importing this module does not import ``httpx`` or ``aiosqlite``; ``httpx`` is
imported when :func:`send_traces` builds its client.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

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

_LOGGER = logging.getLogger("logpose.trace")
_ERROR_BODY = 200
_LOG_BODY = 500

_sleep = asyncio.sleep
_monotonic = time.monotonic


@dataclass(frozen=True)
class SendResult:
    """Outcome of :func:`send_traces`.

    Attributes:
        sent: Traces the endpoint accepted and whose position was committed to the
            cursor. A 2xx batch whose commit found the lock lost is not counted;
            it will be sent again.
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
        max_traces: Most traces to send (or drop) in this call; ``None`` for no limit.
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

    deadline_at = None if deadline is None else _monotonic() + deadline
    sender: _Sender | None = None
    exhausted = False
    try:
        async with _make_client(request_timeout) as client:
            sender = _Sender(
                store, client, endpoint, request_headers, name, token, ttl_ms, retry, deadline_at
            )
            sender.cursor = cursor
            while True:
                done = sender.sent + sender.dropped
                budget = None if max_traces is None else max_traces - done
                if budget is not None and budget <= 0:
                    break
                if sender.expired():
                    sender.error = "deadline reached"
                    break
                items, exhausted = await _collect(
                    store,
                    sender.cursor,
                    min(batch_traces, budget or batch_traces),
                    batch_bytes,
                    version,
                )
                if not items or not await sender.deliver(items) or exhausted:
                    break
    finally:
        try:
            await store.exporter_release(name, token)
        except Exception as exc:
            _LOGGER.warning(
                "send_traces %r: could not release the lock (%s)", name, type(exc).__name__
            )
    assert sender is not None
    return SendResult(
        sender.sent,
        sender.rejected,
        sender.dropped,
        skipped=False,
        caught_up=exhausted and sender.error is None,
        cursor=sender.cursor,
        error=sender.error,
    )


def _classify(status: int) -> Literal["ok", "retry", "split", "stop"]:
    """Map an HTTP status to what the sender does next."""
    if 200 <= status < 300:
        return "ok"
    if status in (400, 413):
        return "split"
    if status in (408, 429) or 300 <= status < 400 or 500 <= status < 600:
        return "retry"
    return "stop"


def _retry_after(response: httpx.Response) -> float | None:
    """``Retry-After`` in seconds; HTTP dates and invalid values give ``None``."""
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _http_error(response: httpx.Response) -> str:
    text = response.text.strip()[:_ERROR_BODY]
    return f"HTTP {response.status_code}: {text}" if text else f"HTTP {response.status_code}"


def _partial_success(response: httpx.Response) -> tuple[int, str]:
    """Rejected span count and server message from an OTLP partial-success body."""
    try:
        data = response.json()
    except ValueError:
        return 0, ""
    partial = data.get("partialSuccess") if isinstance(data, dict) else None
    if not isinstance(partial, dict):
        return 0, ""
    try:
        rejected = int(partial.get("rejectedSpans") or 0)
    except (TypeError, ValueError, OverflowError):
        rejected = 0
    message = partial.get("errorMessage")
    return max(rejected, 0), message if isinstance(message, str) else ""


@dataclass
class _Item:
    """One finished trace read for sending; ``request`` is ``None`` if it failed to encode."""

    seq: int
    trace_id: str
    request: dict[str, Any] | None
    failure: str | None = None


class _Sender:
    """Per-call delivery state: POST with retries, split, drop, and commit the cursor."""

    def __init__(
        self,
        store: Any,
        client: httpx.AsyncClient,
        endpoint: str,
        headers: dict[str, str],
        name: str,
        token: str,
        ttl_ms: int,
        retry: RetryPolicy,
        deadline_at: float | None,
    ) -> None:
        self.store = store
        self.client = client
        self.endpoint = endpoint
        self.headers = headers
        self.name = name
        self.token = token
        self.ttl_ms = ttl_ms
        self.retry = retry
        self.deadline_at = deadline_at
        self.cursor: int | None = None
        self.sent = 0
        self.rejected = 0
        self.dropped = 0
        self.error: str | None = None

    def expired(self) -> bool:
        return self.deadline_at is not None and _monotonic() >= self.deadline_at

    async def deliver(self, items: list[_Item]) -> bool:
        """Send ``items`` in order; False when the call must stop (``error`` is set).

        A 400/413 on several traces splits them in half; the cursor only ever
        moves over a contiguous prefix of accepted or dropped traces.
        """
        first = items[0]
        if first.request is None:
            reason = f"could not be encoded ({first.failure})"
            return await self._reject(first, reason, f"trace {first.trace_id} {reason}")
        outcome, response = await self._post(items)
        if outcome == "stop" or response is None:
            return False
        if outcome == "ok":
            return await self._accept(items, response)
        if len(items) > 1:
            mid = len(items) // 2
            return await self.deliver(items[:mid]) and await self.deliver(items[mid:])
        body = response.text.strip()[:_LOG_BODY]
        reason = f"HTTP {response.status_code}" + (f": {body}" if body else "")
        return await self._reject(first, reason, _http_error(response))

    async def _advance(self, seq: int) -> bool:
        if not await self.store.exporter_advance(
            self.name, self.token, seq, _now_ms() + self.ttl_ms
        ):
            self.error = "lock lost"
            return False
        self.cursor = seq
        return True

    async def _accept(self, items: list[_Item], response: httpx.Response) -> bool:
        if not await self._advance(items[-1].seq):
            return False
        self.sent += len(items)
        rejected, message = _partial_success(response)
        if rejected:
            self.rejected += rejected
            _LOGGER.warning(
                "send_traces %r: endpoint rejected %d span(s): %s",
                self.name,
                rejected,
                message[:_LOG_BODY],
            )
        return True

    async def _reject(self, item: _Item, reason: str, error: str) -> bool:
        """Drop a single unsendable trace, or stop if nothing was accepted yet."""
        if self.sent == 0:
            _LOGGER.warning(
                "send_traces %r: trace %s %s; stopping", self.name, item.trace_id, reason
            )
            self.error = error
            return False
        if not await self._advance(item.seq):
            return False
        self.dropped += 1
        _LOGGER.warning("send_traces %r: dropped trace %s (%s)", self.name, item.trace_id, reason)
        return True

    async def _post(
        self, items: list[_Item]
    ) -> tuple[Literal["ok", "split", "stop"], httpx.Response | None]:
        """POST ``items`` as one request, retrying transient failures."""
        import httpx

        body = json.dumps(
            _merge_requests([i.request for i in items if i.request is not None]),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        attempt = 0
        while True:
            if self.expired():
                self.error = "deadline reached"
                return "stop", None
            if not await self.store.exporter_renew(self.name, self.token, _now_ms() + self.ttl_ms):
                self.error = "lock lost"
                return "stop", None
            attempt += 1
            retry_after: float | None = None
            try:
                response = await self.client.post(self.endpoint, content=body, headers=self.headers)
            except (httpx.LocalProtocolError, httpx.UnsupportedProtocol) as exc:
                return self._fail(type(exc).__name__)
            except httpx.TransportError as exc:
                failure = summary = type(exc).__name__
            except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError) as exc:
                # httpx raises these while building the request, before anything is
                # sent: InvalidURL for a bad endpoint, UnicodeEncodeError (a
                # ValueError) or TypeError for a header value it cannot encode. They
                # are configuration errors, so not retried, and only the type name
                # is reported because the messages may quote header values.
                return self._fail(type(exc).__name__)
            else:
                kind = _classify(response.status_code)
                if kind != "retry" and kind != "stop":
                    return kind, response
                failure = _http_error(response)
                summary = f"HTTP {response.status_code}"
                if kind == "stop":
                    return self._fail(failure)
                retry_after = _retry_after(response)
            if attempt >= self.retry.max_attempts:
                return self._fail(failure)
            delay = self.retry.delay(attempt, retry_after=retry_after)
            if self.deadline_at is not None and _monotonic() + delay > self.deadline_at:
                _LOGGER.warning(
                    "send_traces %r: attempt %d failed (%s); deadline reached before retry",
                    self.name,
                    attempt,
                    summary,
                )
                self.error = "deadline reached"
                return "stop", None
            _LOGGER.debug(
                "send_traces %r: attempt %d failed (%s); retrying in %.2fs",
                self.name,
                attempt,
                summary,
                delay,
            )
            await _sleep(delay)

    def _fail(self, error: str) -> tuple[Literal["stop"], None]:
        _LOGGER.warning("send_traces %r: stopping: %s", self.name, error)
        self.error = error
        return "stop", None


async def _collect(
    store: Any, after: int | None, limit: int, max_bytes: int, version: str
) -> tuple[list[_Item], bool]:
    """Read up to ``limit`` finished traces after ``after`` as OTLP requests.

    Returns the items and whether the roots ran out. A trace that fails to encode
    is returned alone (``request=None``) so it can be dropped or stop the call.
    The read finishes before any network request is made.
    """
    batch: list[_Item] = []
    total = _ENVELOPE_BYTES
    exhausted = True
    gen = store.read_root_spans(after_seq=after)
    try:
        async for seq, root in gen:
            if len(batch) >= limit or (batch and batch[-1].request is None):
                exhausted = False
                break
            spans = [s async for s in store.read_spans(trace_id=root.trace_id)]
            try:
                request = _request(spans, version)
                size = len(json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode())
            except Exception as exc:
                if batch:
                    exhausted = False
                    break
                batch.append(_Item(seq, root.trace_id, None, type(exc).__name__))
                continue
            size -= _ENVELOPE_BYTES
            if batch and total + size + 1 > max_bytes:
                exhausted = False
                break
            batch.append(_Item(seq, root.trace_id, request))
            total += size + 1
    finally:
        await gen.aclose()
    return batch, exhausted
