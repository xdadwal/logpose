# Sending stored traces over OTLP/HTTP

Status: approved by the owner, 2026-12-16.

Owner decisions after review: schema v4 migration kept (created with
`IF NOT EXISTS`, so a hand rollback to version 3 can be upgraded again). Revised
after the final branch review: a single refused trace (400/413 after splitting,
or one that fails to encode) is held back while later traces are sent, and is
dropped only when a later trace in the same call is accepted; ten refusals in a
row with none accepted stop the call; a call that ends with refusals held back
drops nothing. This replaces the earlier "dropped only if a trace was accepted
earlier in the call" rule, which let a refused trace at the head of the cursor
block every later trace, and let one early accept turn a broken endpoint into
mass drops.

Revised after the PR #33 review (owner: "fix all"): held-back traces no longer
count toward `max_traces`, so a refused trace at the head cannot use up a small
limit; `drop_refused=True` drops a refused trace at once, as the escape hatch when
a run of ten or more permanently refused traces would otherwise stall the cursor;
with `deadline=None` the lock TTL is 600 s plus `request_timeout`; a call
cancelled while claiming the lock releases it.

Builder's calls (reviewer, accepted): the lock is renewed per request, not only
per batch; a trace that fails to encode follows the same hold-back rule as a
single-trace 400; a skipped call returns the stored cursor and `caught_up=False`.

## Intent

logpose records each run as an OpenTelemetry GenAI trace in its SQLite store
and can write finished traces to a file with `export_traces()`. Getting them to a
tracing backend (Langfuse, an OpenTelemetry Collector, any OTLP/HTTP endpoint)
currently needs either a Collector reading the files or hand-written code that
POSTs each line and keeps the cursor somewhere.

The owner's site (FastAPI, systemd `ProtectSystem=strict`, one shared `Agent`)
wants to ship traces without running a Collector and without writing that glue.
logpose should own the entire send: read, batch, POST, retry, remember progress,
and keep overlapping runs from double-sending. The application supplies only the
endpoint, the credentials, and the runtime that calls it (a background task, a
systemd timer, cron). logpose starts no timer, loop or thread of its own.

## Goals

- One async function the app calls on its own schedule; each call sends every
  finished trace not yet sent to that destination, then returns.
- Progress (the cursor) is stored by logpose in the same SQLite database, keyed by
  a destination name, so a fresh cron process needs no state of its own.
- Two overlapping calls for the same destination never send the same batch: the
  second one returns at once, reporting that it skipped.
- A failed send loses nothing: the cursor only moves past batches the endpoint
  accepted, and the next call resumes from there.
- Bounded by default (web-app safe limits), with `None` as explicit unlimited,
  like the rest of logpose.
- No new dependency: `httpx` (already a core dependency) and the existing
  OTLP/JSON encoder in `logpose/tracing/export.py`.

## Non-goals

- Live / streaming export from the run path. Spans still go only to SQLite while
  a run executes; sending is always a separate call.
- A scheduler, background loop, `run_forever`, or an exporter object with a
  lifecycle (considered and rejected, see Approaches).
- OTLP/protobuf or gRPC. JSON over HTTP only (protobuf would need a dependency).
- A sync wrapper. Cron scripts call `asyncio.run(send_traces(...))`.
- Filters (`since`, `until`, `session_id`) on the send. It is cursor-only.
- Deleting spans after sending. Retention stays with `purge_traces` and session
  deletion.

## Anti-goals

- Credentials stored, logged, or put into traces. Headers live only in memory for
  the duration of the call.
- Sending affecting agent runs: no shared lock with sessions, no long write
  transactions held across network I/O.
- A permanently failing trace blocking every later trace forever.
- Silent data loss: anything dropped is counted in the result and logged.

## Approaches

Who remembers progress:

- **App stores the cursor** and passes `after=` (as `export_traces` does). Rejected:
  a cron job has no natural place to keep it, and overlap protection would be the
  app's problem too.
- **logpose stores it in SQLite under a name** (chosen by the owner). Also gives a
  place for the overlap lock.

API shape:

- **One function per call** (chosen by the owner): `send_traces(endpoint, ...)`.
  Matches `export_traces`, nothing to open or close, identical in a one-shot cron
  process and a long-lived task. One `httpx.AsyncClient` per call.
- **Exporter object** configured once (`OtlpExporter(...).send()`, `aclose()`).
  Rejected for now: the app must manage its lifecycle and it buys nothing for
  cron. Can be added later as a thin wrapper over the function.
- **Built-in loop** (`run_forever(interval)`). Rejected: the app owns the runtime.

## Design

### Public API

```python
from logpose import send_traces, SendResult

result = await send_traces(
    "https://cloud.langfuse.com/api/public/otel/v1/traces",
    headers={"Authorization": f"Basic {token}"},
    name="langfuse",
    db_path=agent.db_path,
)
```

```python
async def send_traces(
    endpoint: str,
    *,
    headers: Mapping[str, str] | None = None,
    name: str = "default",
    db_path: str | os.PathLike[str] | None = None,
    max_traces: int | None = 1000,          # per call; None = until caught up
    batch_traces: int = 50,                 # traces per POST
    batch_bytes: int = 4 * 1024 * 1024,     # encoded JSON bytes per POST
    request_timeout: float = 10.0,          # per HTTP request, seconds
    deadline: float | None = 60.0,          # whole call, seconds; None = unlimited
    retry: RetryPolicy = <send default>,    # see Failure handling
    drop_refused: bool = False,             # drop refused traces at once (escape hatch)
) -> SendResult: ...
```

```python
@dataclass(frozen=True)
class SendResult:
    sent: int            # traces accepted by the endpoint
    rejected_spans: int  # spans the endpoint reported as rejected (partial success)
    dropped: int         # traces skipped as permanently unsendable (see below)
    skipped: bool        # True: another call held the lock; nothing was done
    caught_up: bool      # True: no finished trace is left after the cursor
    cursor: int | None   # stored cursor after this call
    error: str | None    # why the call stopped early, if it did (no credentials)
```

- `endpoint` must be an `http://` or `https://` URL; it is used as given (the
  caller includes `/v1/traces`). `name` matches `[A-Za-z0-9._-]{1,64}`.
- `db_path` resolves exactly as in `export_traces` / `Agent(db_path=)`.
- `Content-Type: application/json` and a `User-Agent: logpose/<version>` are set
  by logpose; caller headers are added and may override `User-Agent` but not
  `Content-Type`.
- Exported from `logpose` alongside `export_traces`, `ExportResult`.

### What is sent

The same trace selection and encoding as `export_traces` with `after=`: roots
whose `invoke_agent` span has ended, in write order (`export_seq`), each trace
encoded with the existing `_request()` builder. A batch POST body is one
`ExportTraceServiceRequest` whose `resourceSpans` is the concatenation of the
batch's per-trace `resourceSpans` (each trace keeps its own resource with its
`service.name`). The encoder is factored so file export and network send share
it; `export_traces` behaviour does not change.

### Stored state (schema v4)

One migration adds:

```
logpose_exporters (
  name TEXT PRIMARY KEY,
  cursor INTEGER NULL,           -- last export_seq accepted; NULL = from the start
  lock_token TEXT NULL,
  lock_expires_at INTEGER NULL,  -- Unix ms
  updated_at INTEGER NOT NULL
)
```

- Owner decision (2026-12-16): this is a numbered migration (schema v4), as
  every earlier schema change was. Once a database is upgraded, older logpose
  releases refuse to open it; CHANGELOG and README state this (upgrade all
  processes sharing a database together; a rollback needs the version reset to 3).
- A new destination starts from the beginning of the store (like the Collector's
  `start_at: beginning`).
- The cursor is committed after every accepted batch, in its own short
  transaction, so a crash or deadline mid-call keeps the progress made.
- `purge_traces` and session deletion do not touch this table; `export_seq` never
  decreases, so purged rows cannot make the cursor skip or repeat anything.

### Overlap lock

- At start the call claims the row's lock with a random token and an expiry of
  `now + lock_ttl`, in one short write: allowed when no lock is held or the held
  one has expired. If another live lock is held, the call returns
  `SendResult(skipped=True, ...)` immediately; it does not wait.
- `lock_ttl` is internal: `max(deadline, 60s)` plus one request timeout, or
  10 minutes plus one request timeout when `deadline` is `None`, renewed before
  each request and after each batch. A crashed
  process's lock therefore frees itself.
- Every cursor update is conditional on still holding the token
  (`WHERE name = ? AND lock_token = ?`). If the lock was lost (expired and taken
  over), the call stops with `error` set and does not move the cursor.
- The lock is released in `finally`.
- The lock lives in the exporter row only; it never blocks session leases or span
  writes. No write transaction is held across a network request.

### Failure handling

Per POST:

| Response | Action |
|---|---|
| 2xx, no `partialSuccess` rejections | accepted; commit cursor |
| 2xx with `partialSuccess.rejectedSpans > 0` | accepted; add to `rejected_spans`, log one WARNING with the server's `errorMessage`; commit cursor (retrying does not help per OTLP spec) |
| 408, 429, 500, 502, 503, 504, connect/read errors, timeouts | retry per `retry`, honouring `Retry-After`; if attempts run out, stop the call with `error` set, cursor stays at the last accepted batch |
| 413 or 400 on a batch of more than one trace | split the batch in half and send each half (recursively) |
| 413 or 400 on a single trace (or a trace that fails to encode) | hold it back: do not move the cursor past it, continue with the following traces |
| a later trace in the same call is accepted while traces are held back | drop the held-back traces before it: count each in `dropped`, log one WARNING each with its `trace_id` and status, move the cursor past them and the accepted batch |
| 10 refused traces held back in a row, none accepted | stop the call with `error` set to the last refusal; nothing dropped, cursor just before the first held-back trace |
| call ends any other way (end of store, `max_traces`, deadline, lost lock, other error) with traces held back | nothing dropped; cursor just before the first held-back trace; `caught_up=False`; `error` is the last refusal unless another error stopped the call |
| 401, 403, 404, other 4xx | stop the call with `error` set (configuration problem; next call will try again); cursor unchanged |
| other 3xx/5xx | treat as retryable |

- Default `retry` for sending: `RetryPolicy(max_attempts=3, initial_delay=1.0,
  max_delay=10.0, max_retry_after=30.0)`.
- Redirects are not followed (a redirect could forward credentials elsewhere);
  a 3xx is retried like other retryable statuses (up to `max_attempts`) and then an error.
- A single trace whose encoded JSON exceeds `batch_bytes` is sent alone (not
  dropped up front); the endpoint decides.
- `deadline` is checked between requests and also bounds retry sleeps; when it
  passes, the call stops cleanly (`error="deadline reached"`), keeping progress.
- Each POST is bounded as a whole by `min(request_timeout, time left before the
  deadline)` (`asyncio.wait_for`); hitting the bound is retried like a transport
  timeout. A call can therefore overrun `deadline` by at most one request bound.
- Endpoints with userinfo (`user:pass@`) are refused with `LogposeError`;
  credentials go in `headers`. The scheme check ignores case.
- `error` strings carry the status code and a short server message, never
  request headers. Response bodies are truncated to 500 characters when logged.
- Transport or encoding errors other than HTTP status are logged on the
  `logpose.trace` logger; only argument validation raises `LogposeError`
  (bad URL, bad `name`, non-positive limits, non-span store).
- Store failures once the send has started (`sqlite3.Error` or `LogposeError`
  from claim, renew, advance or reads) end the call with
  `error="store error: <ExceptionType>"` and the counts so far; the lock release
  is still attempted (shielded from cancellation).

### Content and privacy

Whatever the traces captured is sent: with `Tracing(capture_content=True)` that
includes prompts and outputs (already scrubbed of known API keys as stored). The
README section says so plainly next to the example.

### Docs and tests

- README "Tracing" gets a "Sending to a backend" subsection: Langfuse example
  (Basic auth from public/secret key), a FastAPI periodic task example, and a cron
  one-liner; the cursor/lock/at-least-once behaviour; the privacy note.
- CHANGELOG entry under Unreleased.
- Tests use `httpx.MockTransport` (no network): batching and body shape, cursor
  commit per batch, resume after failure, retry with `Retry-After`, 413 splitting
  down to a dropped single trace, 401 stop, partial success, overlap (second call
  `skipped`), expired lock takeover, lost lock does not move the cursor,
  deadline stop, `max_traces`, migration from v3, `export_traces` unchanged.

## Delivery guarantee

At-least-once. A batch the endpoint accepted but whose response was lost (or
whose cursor commit failed) is sent again on the next call. Spans carry stable
`trace_id`/`span_id`, so backends that upsert by ID (Langfuse is believed to)
merge repeats; others may show a duplicate.

## Left to the builder

- Where the code lives (suggested `logpose/tracing/send.py`) and how the encoder
  is factored out of `export.py`.
- Whether the exporter-row methods join `SpanStore` or a new protocol (as
  `SummaryStore` did); the SQLite store implements them either way.
- Exact retry/jitter wiring around `RetryPolicy.delay()`.
- Log message wording.
