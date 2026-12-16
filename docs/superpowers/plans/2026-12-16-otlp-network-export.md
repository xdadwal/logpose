# OTLP/HTTP Trace Sending Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `await send_traces(endpoint, headers=..., name=...)` POSTs finished stored traces to an OTLP/HTTP endpoint, with the cursor and an overlap lock kept in SQLite.

**Architecture:** Schema v4 adds `logpose_exporters`; a new optional `ExporterStore` protocol (SQLite implements it) claims/renews/advances/releases a named row. `logpose/tracing/send.py` reads roots after the stored cursor exactly as `export_traces(after=)` does, encodes them with the existing `_request()`, batches them into one `ExportTraceServiceRequest` per POST, and applies the spec's failure table.

**Tech Stack:** Python 3.10–3.13, asyncio, aiosqlite, httpx (already a dependency; imported lazily), pytest + pytest-asyncio (`asyncio_mode = "auto"`), `httpx.MockTransport` in tests.

**Spec:** `docs/superpowers/specs/2026-12-16-otlp-network-export-design.md`

## Global Constraints

- No new dependencies. `import logpose` must not import `httpx` (enforced by `tests/test_public_api.py`): import it inside functions in `send.py`.
- JSON over HTTP only; `Content-Type: application/json` always (caller cannot override); `User-Agent: logpose/<logpose.__version__>` unless the caller sets one.
- `name` matches `[A-Za-z0-9._-]{1,64}`; `endpoint` must start with `http://` or `https://`.
- Defaults: `max_traces=1000`, `batch_traces=50`, `batch_bytes=4*1024*1024`, `request_timeout=10.0`, `deadline=60.0`, `retry=RetryPolicy(max_attempts=3, initial_delay=1.0, max_delay=10.0, max_retry_after=30.0)`. `None` means unlimited for `max_traces` and `deadline`.
- Only argument validation raises `LogposeError`; network/HTTP outcomes are reported in `SendResult`.
- Headers are never stored, logged, or put in `error`. Logged response bodies are truncated to 500 characters. Logger: `logpose.trace`.
- Redirects are not followed (`follow_redirects=False`).
- No write transaction is held across a network request.
- Schema becomes v4; older releases refuse a v4 database (CHANGELOG/README say so).

## Review Focus

1. Endpoint answers 400 to the very first trace (proxy/misconfig): nothing dropped, cursor unchanged, `error` set — test in Task 3 (`test_400_before_any_accept_stops_without_dropping`).
2. Process dies mid-call holding the lock: a later call after expiry takes over and resumes from the last committed batch — Task 1 (`test_claim_takes_over_expired_lock`) and Task 2 (`test_resume_after_failure_continues_from_last_batch`).
3. `purge_traces` runs between two sends: no repeats, no errors — Task 2 (`test_purge_between_sends_no_repeat`).
4. Endpoint redirects (e.g. http→https): credentials are not forwarded, call stops with `error` — Task 3 (`test_redirect_not_followed`).
5. `max_traces` cut-off leaves `caught_up=False`, and the next call continues — Task 2 (`test_max_traces_then_next_call_continues`).

---

### Task 1: Schema v4 and exporter-row store methods

**Files:**
- Modify: `src/logpose/store/sqlite.py` (append a 4th entry to `_MIGRATIONS`; add methods after `purge_spans`)
- Modify: `src/logpose/store/base.py` (add `ExporterStore` protocol after `SpanStore`)
- Modify: `tests/test_store_sqlite.py:81,95,628`, `tests/test_tracing_store.py:93` (expected version 3 → 4)
- Test: `tests/test_store_exporters.py`

**Interfaces:**
- Produces (on `SQLiteStore`, declared by `@runtime_checkable class ExporterStore(Protocol)` in `store/base.py`):
  - `async def exporter_claim(self, name: str, token: str, expires_at_ms: int, now_ms: int) -> tuple[bool, int | None]` — inserts the row if missing (`cursor NULL`); claims when `lock_token IS NULL OR lock_expires_at < now_ms`. Returns `(claimed, stored_cursor)`; stored cursor is returned also when not claimed.
  - `async def exporter_renew(self, name: str, token: str, expires_at_ms: int) -> bool` — `UPDATE ... WHERE name=? AND lock_token=?`; True if a row changed.
  - `async def exporter_advance(self, name: str, token: str, cursor: int, expires_at_ms: int) -> bool` — sets cursor, renews expiry and `updated_at`, same token condition.
  - `async def exporter_release(self, name: str, token: str) -> None` — clears lock if token matches.

- [ ] **Step 1: Write failing tests** in `tests/test_store_exporters.py` (reuse the `manager.reset_stores_for_tests()` autouse fixture and `LOGPOSE_DB_PATH` pattern from `tests/test_tracing_export.py`):
  - `test_new_db_is_v4_with_exporters_table`: `SELECT version FROM logpose_schema` == 4; `logpose_exporters` exists with columns `name, cursor, lock_token, lock_expires_at, updated_at`.
  - `test_migrates_v3_db_to_v4`: build a v3 db by opening with migrations `[:3]` (or by creating via store then `UPDATE logpose_schema SET version=3; DROP TABLE logpose_exporters`), reopen → version 4, existing spans still readable.
  - `test_claim_new_name_returns_none_cursor`: `exporter_claim("lf","t1",2000,1000) == (True, None)`.
  - `test_second_claim_while_live_is_refused`: after t1 claims to 2000, `exporter_claim("lf","t2",3000,1500) == (False, None)`.
  - `test_claim_takes_over_expired_lock`: t1 claims to 2000, advances cursor to 7; `exporter_claim("lf","t2",5000,2001) == (True, 7)`; then `exporter_advance("lf","t1",9,6000)` is False and cursor stays 7.
  - `test_release_only_with_token`: release with wrong token leaves lock; with right token, a new claim at the same `now` succeeds.
  - `test_names_are_independent`: claiming "a" does not block "b".
- [ ] **Step 2: Run** `pytest tests/test_store_exporters.py -v` — Expected: FAIL (no table / no methods).
- [ ] **Step 3: Implement.** Migration entry:
  ```
  "CREATE TABLE logpose_exporters (name TEXT PRIMARY KEY, cursor INTEGER NULL, "
  "lock_token TEXT NULL, lock_expires_at INTEGER NULL, updated_at INTEGER NOT NULL)"
  ```
  Each method is one `_transaction`/`_write` call (claim: `INSERT OR IGNORE` then conditional `UPDATE`, then `SELECT cursor`, all in one immediate transaction). `updated_at` uses `_now_ms()`. Update the four version-3 assertions to 4.
- [ ] **Step 4: Run** `pytest tests/test_store_exporters.py tests/test_store_sqlite.py tests/test_tracing_store.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(store): schema v4 exporter cursor and lock rows"`.

---

### Task 2: `send_traces` happy path, batching, cursor, lock

**Files:**
- Create: `src/logpose/tracing/send.py`
- Modify: `src/logpose/tracing/export.py` (add `_merge_requests`; no behaviour change)
- Test: `tests/test_tracing_send.py`

**Interfaces:**
- Consumes: Task 1 `ExporterStore` methods; `export._request(spans, version) -> dict`; `store.read_root_spans(after_seq=)`, `store.read_spans(trace_id=)`; `manager.get_store(path=manager.db_path(db_path))`; `logpose.retry.RetryPolicy`.
- Produces:
  - `export._merge_requests(requests: list[dict[str, Any]]) -> dict[str, Any]` — `{"resourceSpans": [rs for r in requests for rs in r["resourceSpans"]]}`.
  - `@dataclass(frozen=True) class SendResult` with fields in spec order: `sent: int, rejected_spans: int, dropped: int, skipped: bool, caught_up: bool, cursor: int | None, error: str | None`.
  - `async def send_traces(endpoint: str, *, headers: Mapping[str, str] | None = None, name: str = "default", db_path: str | os.PathLike[str] | None = None, max_traces: int | None = 1000, batch_traces: int = 50, batch_bytes: int = 4 * 1024 * 1024, request_timeout: float = 10.0, deadline: float | None = 60.0, retry: RetryPolicy = SEND_RETRY_POLICY) -> SendResult`
  - Test seams (module-level, monkeypatched in tests): `_make_client(timeout: float) -> httpx.AsyncClient` (returns `httpx.AsyncClient(timeout=timeout, follow_redirects=False)`), `_sleep = asyncio.sleep`, `_monotonic = time.monotonic`, `_now_ms` imported from `logpose.agent`.
  - `SEND_RETRY_POLICY = RetryPolicy(max_attempts=3, initial_delay=1.0, max_delay=10.0, max_retry_after=30.0)`.

Lock TTL: `ttl_s = (max(deadline, 60.0) + request_timeout) if deadline is not None else 600.0`; claim at start, renew before every request (`exporter_renew`; False → stop with `error="lock lost"`), advance after every accepted batch, release in `finally`. Skipped call returns `SendResult(0,0,0,skipped=True,caught_up=False,cursor=<stored>,error=None)` without contacting the endpoint.

Batching: iterate roots after the stored cursor; encode each trace; add to the current batch until `batch_traces` reached or adding it would exceed `batch_bytes` (a single oversized trace forms its own batch); stop collecting at `max_traces`. `caught_up=True` only when the root iterator was exhausted and every batch was accepted.

- [ ] **Step 1: Write failing tests** in `tests/test_tracing_send.py`. Helpers: copy `_span/_tid/_sid/_put` from `tests/test_tracing_export.py`; a `Recorder` fixture that monkeypatches `send._make_client` to return `httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)` and records each `request` (method, url, headers, parsed JSON body); default handler returns `200 {}`.
  - `test_sends_all_finished_traces_in_one_batch`: 3 traces → 1 POST to the endpoint; body `resourceSpans` length 3; trace ids equal the 3 put; result `sent==3, caught_up is True, skipped is False, error is None`.
  - `test_headers_content_type_and_user_agent`: caller `{"Authorization": "Basic x", "Content-Type": "text/plain"}` → request has `Authorization: Basic x`, `Content-Type: application/json`, `User-Agent: logpose/<logpose.__version__>`.
  - `test_unfinished_root_not_sent`: a root with only a child stored (no root) is not sent; after the root is written, next call sends it.
  - `test_batch_traces_splits_posts`: 5 traces, `batch_traces=2` → 3 POSTs with 2,2,1 traces.
  - `test_batch_bytes_splits_posts`: `batch_bytes` set just above one trace's encoded size → one trace per POST.
  - `test_second_call_sends_nothing_new`: second call → 0 POSTs, `sent==0, caught_up is True`, same `cursor`.
  - `test_cursor_committed_per_batch`: handler returns 200, 200, then 401 for the 3rd POST (`batch_traces=1`, 3 traces) → stored cursor equals the 2nd root's seq (`result.cursor`), next call (200s) sends only the 3rd.
  - `test_resume_after_failure_continues_from_last_batch`: same as above but asserts trace ids across both calls have no repeats and no gaps.
  - `test_max_traces_then_next_call_continues`: 5 traces, `max_traces=2` → `sent==2, caught_up is False`; next call `max_traces=None` sends the other 3.
  - `test_overlapping_call_is_skipped`: claim the row with a live token directly via the store, then `send_traces` → `skipped is True`, 0 POSTs.
  - `test_names_have_separate_cursors`: send with `name="a"` then `name="b"` → both send all traces.
  - `test_purge_between_sends_no_repeat`: send 2 traces, `purge_traces` them, put 1 newer trace, send → exactly the new one.
  - `test_invalid_arguments_raise`: `"ftp://x"`, `name="bad name"`, `batch_traces=0`, `batch_bytes=0`, `request_timeout=0`, `max_traces=0`, `deadline=0` each raise `LogposeError`.
  - `test_lock_released_after_call`: after a call, `exporter_claim(name, "x", far, now)` returns `(True, cursor)`.
- [ ] **Step 2: Run** `pytest tests/test_tracing_send.py -v` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `send.py` per the interfaces above, and `_merge_requests` in `export.py`. Failure handling in this task: any non-2xx stops the call with `error=f"HTTP {status}"` (Task 3 refines it).
- [ ] **Step 4: Run** `pytest tests/test_tracing_send.py tests/test_tracing_export.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(tracing): send_traces over OTLP/HTTP with stored cursor and lock"`.

---

### Task 3: Failure handling

**Files:**
- Modify: `src/logpose/tracing/send.py`
- Test: `tests/test_tracing_send.py`

**Interfaces:**
- Consumes: Task 2 `send_traces`, seams `_sleep`, `_monotonic`, `_make_client`; `RetryPolicy.delay(failed_attempt, retry_after=)`.
- Produces: no new public names. Internal classification `_classify(status: int) -> Literal["ok","retry","split","stop"]` per the table below.

Rules (spec table, plus owner decisions):

| Outcome | Action |
|---|---|
| 2xx | accept; if body JSON has `partialSuccess.rejectedSpans > 0`, add to `rejected_spans` and log one WARNING with `errorMessage` |
| 408, 429, 5xx, 3xx, `httpx.TransportError`/`TimeoutException` | retry with `retry.delay(n, retry_after=<parsed Retry-After seconds or None>)` until `max_attempts`; then stop, `error="HTTP <s>: <body[:200]>"` or `error="<ExceptionClass>"` |
| 3xx after retries | as above; never followed |
| 400/413 on >1 trace | split in half, send each half (recursively, in order) |
| 400/413 on 1 trace, and ≥1 trace accepted earlier in this call | `dropped += 1`, WARNING with `trace_id` and status, advance cursor past it, continue |
| 400/413 on 1 trace, nothing accepted yet in this call | stop, `error` set, cursor unchanged, `dropped` unchanged |
| 401, 403, 404, other 4xx | stop, `error` set |
| trace fails to encode (exception from `_request`/`json.dumps`) | treated like a single-trace 400 (same "accepted earlier" rule) |
| `deadline` passed (checked before each request and before each sleep; a sleep never runs past it) | stop, `error="deadline reached"`, progress kept |

- [ ] **Step 1: Write failing tests** (patch `send._sleep` to record delays without sleeping; patch `send._monotonic` with a controllable clock):
  - `test_retries_then_succeeds`: 503, 503, 200 → `sent==N`, recorded delays `[≈1.0, ≈2.0]` (jitter tolerance ±20%).
  - `test_retry_after_honoured`: 429 with `Retry-After: 7` then 200 → first delay == 7.
  - `test_retries_exhausted_stops_with_error`: 503 ×3 → `error` contains `"503"`, `sent==0`, cursor unchanged, exactly 3 POSTs.
  - `test_transport_error_is_retried`: handler raises `httpx.ConnectError` then returns 200 → `sent==N`.
  - `test_401_stops_without_retry`: 401 → 1 POST, `error` contains `"401"`, cursor unchanged.
  - `test_error_never_contains_headers`: 401 with `Authorization: Basic SECRET` → `"SECRET" not in result.error`.
  - `test_413_splits_batch`: 4 traces in one batch; handler returns 413 when body has >1 trace else 200 → `sent==4`, POST sizes `[4,2,1,1,2,1,1]`.
  - `test_single_trace_400_dropped_after_accept`: traces A,B,C (`batch_traces=1`); B → 400 → `sent==2, dropped==1`, cursor at C's seq, WARNING logged with B's trace id (use `caplog` on `logpose.trace`).
  - `test_400_before_any_accept_stops_without_dropping`: every POST → 400 → `dropped==0, sent==0`, `error` contains `"400"`, cursor `None`.
  - `test_partial_success_counts_and_advances`: 200 with `{"partialSuccess": {"rejectedSpans": "3", "errorMessage": "bad attr"}}` → `rejected_spans==3`, cursor advanced, WARNING contains `"bad attr"`.
  - `test_redirect_not_followed`: 307 to another host ×3 → no request to the other host, `error` contains `"307"`.
  - `test_deadline_stops_cleanly`: `deadline=5`, clock advances 3s per POST, `batch_traces=1`, 5 traces → stops after 2 accepted, `error=="deadline reached"`, cursor at 2nd root.
  - `test_lost_lock_does_not_move_cursor`: in the handler, overwrite the row's `lock_token` via the store → result `error=="lock lost"`, stored cursor not advanced past the batch accepted before the takeover.
- [ ] **Step 2: Run** `pytest tests/test_tracing_send.py -v` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** the table in `send.py`.
- [ ] **Step 4: Run** `pytest tests/test_tracing_send.py -v` — Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(tracing): send_traces retries, splitting and drop rules"`.

---

### Task 4: Public API, docs, changelog

**Files:**
- Modify: `src/logpose/__init__.py` (import and `__all__`: `SendResult`, `send_traces`)
- Modify: `tests/test_public_api.py` (`EXPECTED_API` += `"SendResult"`, `"send_traces"`)
- Modify: `README.md` (new `### Sending to a backend` after `### Export`, before `### Purging`)
- Modify: `CHANGELOG.md` (`## [Unreleased]`)

**Interfaces:**
- Consumes: Task 2 `send_traces`, `SendResult`.

- [ ] **Step 1: Update `EXPECTED_API`**, run `pytest tests/test_public_api.py -v` — Expected: FAIL.
- [ ] **Step 2: Export** from `logpose/__init__.py` next to `export_traces`; run the same test — Expected: PASS, including the lazy-import test (no `httpx` on `import logpose`).
- [ ] **Step 3: README** subsection covering: Langfuse example (`Basic base64(public:secret)`, endpoint `https://cloud.langfuse.com/api/public/otel/v1/traces`, EU/US host note); a FastAPI lifespan periodic-task example; a cron one-liner using `asyncio.run`; the stored cursor per `name`, overlap skip, at-least-once delivery; the 400/413 drop rule; that captured content is sent when `capture_content=True`; that schema v4 databases cannot be opened by older releases (upgrade all processes together; rollback needs `UPDATE logpose_schema SET version = 3`).
- [ ] **Step 4: CHANGELOG** under Unreleased: Added `send_traces()`/`SendResult`; Changed: schema v4 (`logpose_exporters`), older releases refuse upgraded databases.
- [ ] **Step 5: Full suite** `pytest -q` and `ruff check . && ruff format --check .` (and `mypy src` if configured in `pyproject.toml`) — Expected: all pass.
- [ ] **Step 6: Commit** `git commit -m "docs: send_traces README and changelog; export public API"`.
