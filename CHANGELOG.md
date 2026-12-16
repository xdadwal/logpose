# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.1] - 2026-12-17

### Fixed

- With `capture_content=True`, each `chat` span's `gen_ai.input.messages` now
  starts with the system prompt as a `system` message, so backends that read a
  call's input only from that attribute (such as Langfuse) show it. It is still
  recorded as `gen_ai.system_instructions` on the `invoke_agent` span.

## [0.3.0] - 2026-12-16

### Added

- `send_traces()` and `SendResult`: POST finished traces to an OTLP/HTTP endpoint
  (for example Langfuse) as JSON. Progress is stored per `name`, overlapping calls
  skip, delivery is at-least-once, and transient failures are retried. A trace the
  endpoint refuses (`400`/`413`) or that cannot be encoded is held back and dropped
  only when a later trace in the same call is accepted; ten refusals in a row stop
  the call, and `drop_refused=True` drops refused traces at once to get past them.
  Traces captured with `capture_content=True` are sent.

### Changed

- The span database schema is now version 4 (new `logpose_exporters` table for
  send cursors and locks). Releases before this one refuse a database upgraded by
  it: upgrade every process sharing a database together. To roll back, run
  `UPDATE logpose_schema SET version = 3`; upgrading again afterwards works.

## [0.2.0] - 2026-11-26

### Added

- `current_time` built-in tool: the current date and time in an IANA time zone
  (default UTC), e.g. `Thursday, 26 November 2026, 14:05 IST (Asia/Kolkata)`.
  An unknown zone returns a message with an example instead of raising.
- Per-run `extra=` on `run`, `stream`, `run_sync`, `stream_sync` and
  `SyncAgent.run`/`stream`, merged over `Agent(extra=...)` for every model call
  of that run (for example a per-visitor `safety_identifier` on a shared agent).
  Reserved request fields raise `LogposeError`. The `invoke_agent` span records
  the key names (never values) as `logpose.request.extra_keys`.
- `Agent(db_path=, session_ttl=)` set where sessions live and how long they last
  (default 30 days; each write stamps `expires_at = now + session_ttl`). An
  explicit `db_path` is fixed at construction; otherwise `LOGPOSE_DB_PATH` or
  `logpose.db` is resolved at each use, as before. `Agent.db_path` returns the
  resolved path. `export_traces(db_path=)` reads a chosen database.
- `Agent.load_session(session_id)` and `SyncAgent.load_session`: the full stored
  history for display, without a lease; `[]` for an unknown or expired session;
  never deletes or extends.

### Changed (defaults)

- **Breaking:** the output ceiling is now sent as `max_completion_tokens`
  instead of `max_tokens`, as OpenAI's reasoning models require. A server that
  only understands `max_tokens` may ignore the new field (no output cap) or
  reject it; use `OpenAICompatProvider(max_tokens_field="max_tokens")` (or
  `Agent(..., max_tokens_field="max_tokens")`) for such servers.
- `max_tokens` or `max_completion_tokens` in `extra_body` or `Agent(extra=...)`
  now replaces logpose's ceiling field; only the caller's field is sent.
- `Agent` `max_tokens` default raised from 8192 to 16384. A full-length reply
  can exceed the 120 s `provider_turn_timeout` on slower models; raise the
  deadlines too if replies run that long.
- **Breaking:** servers that hard-reject a large output ceiling (for example
  DeepSeek, some Groq models, vLLM with a small `max_model_len`) now fail with a
  400 under the 16384 default; lower `max_tokens=` (8192 or less).

- **Breaking: context compaction is now on by default.** `context_policy` now
  defaults to the built-in policy instead of `None`; pass `context_policy=None`
  for the previous full-history behavior. Requests over about 85% of the input
  budget (default 32,000 tokens) are summarized, and long earlier tool outputs
  are sent as pointers. Stored history is unchanged. What this changes for
  existing apps:
  - logpose budgets for a 128,000-token window unless you set `context_window`,
    but refuses nothing before sending unless you set it: with an explicit
    `context_window`, requests estimated above `context_window - max_tokens`
    raise `ContextOverflowError`. Small local models should set it, so logpose
    compacts before the server rejects. On large-window models raise
    `context_budget` too (the default 32,000 summarizes at about 27,000 tokens)
    if you want long verbatim context.
  - The system prompt is never compacted, but it counts toward the budget.
  - A `recall_tool_output` tool now appears in every request that has tools.
    Allow-list gates in `on_tool_call` must allow it, and tests asserting the
    exact tool specs sent will change.
  - Summaries are extra, billed model calls (counted in the run's usage). The
    summary cache lives on the `Conversation` or session; apps that rebuild
    `Conversation(...)` per request without sessions re-summarize every time.
- Session database schema v2 (persisted summaries) migrates automatically.

### Changed (dependencies)

- `aiosqlite>=0.20` is now a core dependency, imported lazily on first session use.

### Added

- OpenTelemetry GenAI tracing, off by default: `Agent(tracing=Tracing(...))`,
  `LOGPOSE_TRACE`, `LOGPOSE_TRACE_CONTENT`. Spans are stored in the SQLite store
  (schema v3, migrated automatically) by a background writer with bounded queues.
- `export_traces()` and `ExportResult`: OTLP/JSON export (one trace per line,
  Collector `otlpjsonfile` compatible) with `since`/`until`/`session_id` and an
  exactly-once incremental `after=result.cursor` (unfiltered only: `after=` with a
  filter raises, and a filtered export returns `cursor=None`);
  `Agent.purge_traces(older_than)` to delete old spans.
- Optional `SpanStore` protocol for the span methods: a `SessionStore` without
  them runs with tracing disabled (one WARNING).
- `run(..., run_id=..., metadata=...)` for caller-chosen run IDs and run labels,
  recorded on spans, `RuntimeContext` and `RunRecord`.
- Input guardrails: `Agent(input_guardrails=[...], guardrail_mode="blocking" | "parallel")`
  screen each run's new user message. Adds `GuardrailInput`, `GuardrailVerdict`,
  `GuardrailResult`, `InputGuardrail`, `pattern_guard`, `openai_decision_guard`
  (OpenAI Decisions API only) and `GuardrailTripped` (raised for `output_type`
  runs). A block returns the guard's placeholder with `stop_reason="refusal"` and
  `RunResult.guardrail`, and leaves the conversation and session history
  untouched. Emits the content-free `guardrail.decided` event; guard usage on
  `GuardrailVerdict.usage` counts in run usage.
  `openai_decision_guard` takes its key from `api_key=` or the dedicated
  `LOGPOSE_GUARD_API_KEY` variable (never `LOGPOSE_API_KEY` or
  `OPENAI_API_KEY`; missing raises at construction), takes `name=`, and bounds the whole call by `timeout`. Guards see
  the prompt text exactly as sent; a guarded prompt with non-text content is
  blocked as `"error"` ("unsupported content"). A parallel-mode block counts
  the usage of a first turn that already finished.
- Session `RunRecord` outcome `"blocked"` for runs stopped by an input guardrail.
- Context compaction: tool-output pointers with an automatic
  `recall_tool_output` tool, a calibrated model-written summary of older turns
  (first turn pinned, assistant-role summary, persisted with sessions), and a
  reactive summary-and-retry on context-length rejections. New `Agent` options
  `context_window`, `context_budget`, `compaction_threshold`,
  `compaction_target` and `pointer_min_chars`; `ContextOverflowError`; the
  `context.compacted` and `context.summarizing` runtime events. Reactive retry recognizes OpenAI-style,
  vLLM, llama.cpp ("context size", `exceed_context_size_error`) and LM Studio
  ("context length") rejections. Token estimates count non-ASCII text by
  character and leave out reasoning the provider does not re-send. The summary
  is bounded to 15% of the input budget (a stated word limit plus truncation)
  while its call keeps the agent's `max_tokens` (at least 2,048) as room for
  reasoning; failed summaries back off exponentially (1, 2, 4 … at most 16 new
  caller turns between attempts); no summary is made when it cannot get the request
  under the target (large pinned first turn, system prompt or tool schemas), and
  the summarizer treats the transcript as data, not instructions. Optional
  `SummaryStore` protocol for direct summary access (`SessionStore` does not
  require it).
- Sessions: `agent.run/stream(..., session_id=...)` and
  `async with agent.session(sid)` persist history and run records in SQLite
  (`LOGPOSE_DB_PATH`, default `logpose.db`) with a per-session lease. Adds
  `SessionHandle`, `Agent(session_wait=...)`, `Agent.purge_expired_sessions()`,
  `Agent.delete_session()` and `SessionBusyError`. The sync facade accepts the same
  arguments and `SyncAgent.session(...)` as a `with` block. Leaving an
  `agent.session(...)` block closes streams still open on it (each concurrently,
  within its own bounded exit), waits up to 6 s for an abandoned run record to
  free the database, then gives the save its own 8 s, so a busy database can
  cost such a stream its run record (logged) but not the block's messages or
  lease release.
- Structured output: `agent.run(..., output_type=Model)` (also on `stream`, the sync
  facade, and as an `Agent` default) returns a validated `RunResult[T].output`,
  enforced only via strict `json_schema` `response_format`. `output_retries`
  sets the correction-turn budget (default 1).
- `OutputValidationError`, `OutputRefusalError` and
  `StructuredOutputUnsupportedError` (a `ProviderError`).
- `CompletionDone.refusal` carries a provider refusal.
- `Agent(run_timeout=320)`: a wall-clock deadline for a whole run, including
  provider retries and tool execution. Expiry raises the new
  `RunTimeoutError` (with partial messages), emits `run.timed_out`, and is never
  retried. `None` disables it.
  It interrupts only awaits logpose makes, never caller code between streamed
  events. Cancelled tools run their terminators and get error results (and
  `tool_observer` outcomes), so the conversation stays valid. A provider error
  that cannot be retried within the remaining time surfaces as itself.

### Changed

- **Breaking:** `Agent(model=...)` is required; a blank model raises
  `LogposeError`. Model discovery happens only for an explicit `model="auto"`.
- **Breaking:** web-app safe defaults for every value that could otherwise run
  unbounded (each accepts `None` for unlimited): `provider_turn_timeout=120`,
  HTTP timeouts connect 5 s / read 60 s / write 10 s / pool 5 s,
  `max_tokens=8192` (the provider's former 4096 is gone), `max_iterations=10`,
  `tool_timeout=30`, and `RetryPolicy(max_attempts=2, max_delay=4.0,
  max_retry_after=10.0)`. The `"default"` sentinel for `provider_turn_timeout`
  is rejected.

### Removed

- **Breaking:** `logpose.shell`, `logpose.workspace` (the shell, `read_file`,
  `list_dir` and grep tool builders) and all of `logpose.web` (page fetch and
  DuckDuckGo search helpers), along with the optional `web` extra. Define your
  own tools with `@tool`. `make_recall_tool` is no longer public;
  `recall_tool_output` is unchanged.
- **Breaking:** the `docker` provider and its `docker-models` alias. Point
  `openai-compat` at Docker Model Runner instead:
  `Agent("openai-compat", model="auto", base_url="http://localhost:12434/engines/v1")`.
- **Breaking:** all provider-specific defaults. `openai-compat` no longer reads
  `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY`, or `DOCKER_*`, and its
  `api_key_env` and `model` arguments are gone. It reads only
  `LOGPOSE_BASE_URL` and `LOGPOSE_API_KEY`; blank values count as unset.
- **Breaking:** `Provider.model_default` is no longer part of the provider
  protocol, and `DEFAULT_PROVIDER_TURN_TIMEOUT`, `DEFAULT_CLOUD_TURN_TIMEOUT`,
  `DEFAULT_LOCAL_TURN_TIMEOUT`, and `LOCAL_TURN_TIMEOUT_MULTIPLIER` are removed.
- **Breaking:** logpose now ships only OpenAI-compatible Chat Completions
  backends (`openai-compat`; `docker` was removed later, see above). Removed the `anthropic`, `claude-code`,
  `openai` (Responses API), `codex`, and `zai` providers, the Z.ai MCP web-search
  backend, the `logpose.auth` package, the
  `logpose[anthropic]` extra, and `examples/codex.py`. OpenAI models remain
  reachable through `openai-compat`. The previous multi-provider codebase is
  preserved on the `archive/multi-provider` branch.
- **Breaking:** `Agent` no longer defaults to a provider; pass one explicitly.
- **Breaking:** `ProviderInfo` drops `officially_supported`, `credential_module`,
  `credential_kind`, and `credential_verify`. `CredentialKind` drops
  `"subscription"`, `WireApi` is now only `"chat-completions"`, and
  `ProviderStatus.credential` no longer reports `"oauth"`.

### Added

- Optional sync/async request context policies operating on detached inputs,
  preserving canonical history and failing explicitly before inference.

- Optional async tool persistence callback with detached intent/outcome data and
  explicit failures that stop execution rather than asking the model to retry.

- Z.ai Coding Plan provider (`zai`) with separate `ZAI_KEY` credentials, GLM-5.3-Flash
  default, low/high/max reasoning effort, and preserved tool-call reasoning.
- Opt-in reasoning replay for compatible Chat Completions servers, without changing
  generic or Docker defaults.

### Documentation

- Reworked the README around logpose's use cases, embeddable agent loop,
  supported authentication paths, local-model workflow, and future roadmap.
- Made API-key authentication the default in the primary weather example and
  labeled the Claude Code and Codex subscription integrations as experimental.
- Added the approved runtime robustness and release-readiness implementation
  plan, including locked decisions, acceptance gates, and a PR tracker.

### Added

- `Agent(max_iterations=None)` explicitly disables the provider-step cap while
  preserving cancellation and provider/tool deadlines. The default remains 25
  steps; unattended callers should retain an application-owned run deadline.
- **Centralized provider retries** — `Agent(retry_policy=RetryPolicy(...))`
  owns retry behavior across providers. The default makes three total attempts
  for retryable pre-delta failures, with bounded exponential backoff, jitter, and
  `Retry-After` support. Failures after streamed output are marked partial and
  never replayed.
- `ProviderError` now carries optional request ID, provider error code,
  retry-after delay, partial-stream state, and attempt count. Anthropic SDK
  retries are disabled so logpose remains the sole retry owner.
- Complete provider-turn deadlines are now enforced by `Agent`: 15 minutes for
  cloud and generic providers, and 30 minutes for Docker Model Runner. Pass
  `provider_turn_timeout=` to override the default or `None` to disable it.
- `Agent` now limits tool execution to eight concurrent handlers shared across
  its runs, queues additional calls, and applies a 300-second execution timeout
  after capacity is acquired. Timed-out calls return error results; late
  synchronous results are discarded.
- **Safe tool errors** — tool handler failures now return only the tool name,
  exception type, and a correlation ID by default. Use the explicit
  `tool_error_mode="message"` / `"traceback"` options or a custom
  `tool_error_formatter` when the model is allowed to receive more detail.
- **Actionable authentication failures** — HTTP 401 responses now raise
  `AuthError` rather than entering the provider retry path. Messages direct
  API-key users to the relevant setting and experimental subscription users to
  sign in again with their CLI.
- **Optional Anthropic SDK** — the base install now supports OpenAI, Codex,
  Docker Model Runner, and OpenAI-compatible providers without the Anthropic
  SDK. Install `logpose[anthropic]` to use the Anthropic API or experimental
  Claude Code integration.
- **Codex provider** (`codex`) — `Agent("codex")`, driving OpenAI's Responses API
  against the Codex subscription endpoint (`chatgpt.com/backend-api/codex`) on a
  credential from `codex login`. Built on `httpx`, so it adds no dependency.
  Always streams. `reasoning_effort` selects depth
  (`low`/`medium`/`high`/`xhigh`/`max`); `$CODEX_MODEL` and `$CODEX_BASE_URL`
  override the defaults.
- **OpenAI provider** (`openai`) — the same Responses API with an
  `$OPENAI_API_KEY` against `api.openai.com/v1`. Distinct from `openai-compat`,
  which speaks Chat Completions: that API has no field able to carry a reasoning
  model's chain of thought across a tool call, so multi-step tool use on a
  reasoning model loses it every turn. Defaults to `gpt-5.1` and reads
  `$OPENAI_RESPONSES_MODEL` / `$OPENAI_RESPONSES_BASE_URL`, deliberately *not*
  `openai-compat`'s `$OPENAI_MODEL` / `$OPENAI_BASE_URL`.
- **Claude Code provider** (`claude-code`) — the Anthropic Messages API on a
  Claude Code subscription token, with the identity line and the OAuth beta
  header. `anthropic` is now API-key-only.
- **Provider discovery**, so an embedding application can build a picker without
  hardcoding a table of its own. Three calls, separate because they cost very
  different amounts:
  - `provider_catalog()` / `provider_info(name)` return `ProviderInfo` — name,
    aliases, wire API, credential kind, default model, configuring env vars, and
    two flags a UI would otherwise hardcode: `officially_supported` (`False` for the
    subscription backends) and `preserves_reasoning` (`False` for Chat Completions,
    which cannot carry a reasoning model's chain of thought across a tool call).
    Pure data — no credential is read, no provider module is imported, nothing
    touches the network. The metadata is declared beside `register()` rather than on
    the provider classes precisely so asking what the options are cannot drag in a
    vendor SDK; a test pins each declaration against the class it describes.
  - `await provider_status()` returns `ProviderStatus` — whether each backend is
    usable right now, with `detail` carrying the same actionable message the provider
    would have raised. Async and opt-in because it reads credential stores, including
    a Keychain subprocess. Never raises for an absent credential.
  - `provider.list_models()` is now implemented by **every** built-in provider, over
    three mechanisms: `GET /models` for the Responses and Chat Completions backends,
    and the SDK's `models.list` for the Anthropic pair. Both `GET /models` response
    shapes are accepted (`data[].id` and the Codex backend's `models[].slug`).
- `register()` accepts an optional `info=ProviderInfo(...)`. Third-party providers
  that omit it stay fully resolvable and are simply absent from the catalog.
- `CODEX_CLIENT_VERSION` — the Codex `GET /models` endpoint requires a
  `client_version` query parameter and **gates its answer on it**; a lower version is
  served a different, sometimes larger, set. Pinned to a constant for reproducibility
  and overridable with `client_version=`.
  - Model reasoning round-trips as a verbatim `RawBlock`, not a `ThinkingBlock`.
    The Responses API returns reasoning as a sibling output item carrying an
    opaque `encrypted_content` blob that must be resent byte-exact and in
    position, and it has nowhere to live in `ThinkingBlock` — which also produces
    empty-thinking blocks at low effort, where the summary is often absent.
    `ThinkingDelta` events still stream from the summary channel.
  - `store` is always `false`: logpose owns the history, and the subscription
    backend requires it.
  - `max_tokens` is omitted on the subscription endpoint, which answers
    `400 Unsupported parameter: max_output_tokens`; it is sent and honoured on
    `api.openai.com`. Both verified against the live backends.
  - Whether a turn carries a reasoning item is a backend property, not a bug:
    `api.openai.com` emits one on a tool-calling turn, the Codex subscription
    backend frequently does not. Both observed live.
  - The turn is assembled from `response.output_item.done` events, with a
    *populated* terminal `response.output` preferred when one arrives. The
    subscription backend sends `"output": []` on `response.completed` and delivers
    everything incrementally, so an empty array is never treated as authoritative.
  - A `Conversation` is tied to the backend that produced it. Anthropic thinking
    blocks handed to Codex are dropped rather than raising, since a Conversation
    crossing backends should lose reasoning, not crash.
- **Codex / ChatGPT credential resolution** (`logpose.auth.codex`) — reads
  `~/.codex/auth.json` (or `$CODEX_HOME`) **read-only**, takes expiry from the
  access token's own `exp` claim since the file records none, and refreshes
  single-flight in memory. Subscription-first precedence, with the store
  deliberately outranking `$OPENAI_API_KEY` — the reverse of the Anthropic
  ordering, because `codex login` writes only to `auth.json` and there is no
  `CODEX_OAUTH_TOKEN` to sit above it. A rotated refresh token is **not** written
  back: that would race the Codex CLI for the file.
- **`compat_codex_cli`** — dresses subscription requests as the Codex CLI's (the
  identity line ahead of `instructions`, plus `originator: codex_cli_rs`).
  Defaults to on for OAuth and off for an API key, mirroring `compat_claude_code`.
- `examples/codex.py` — a runnable Codex example.

### Changed

- **BREAKING — one provider per credential, not per vendor.** `anthropic` accepts
  only an API key and `codex` only a subscription token; the subscription and
  API-key paths for each vendor are now separate registered providers
  (`anthropic`/`claude-code`, `openai`/`codex`) over a shared private base
  (`providers/_anthropic_base.py`, `providers/_responses.py`). `known_providers()`
  is now `["anthropic", "claude-code", "codex", "docker", "docker-models",
  "openai", "openai-compat"]`.

  `Agent("anthropic", auth_token=...)` and `Agent("anthropic",
  compat_claude_code=...)` become `Agent("claude-code", ...)`.

  The motivation was that both all-in-one providers branched on the credential
  kind — endpoint, headers, identity line, and on the Responses side whether
  `max_output_tokens` was even a legal field — and that kind is not known until
  the first request. `AnthropicProvider` had to rebuild its SDK client if the kind
  changed between turns, and the Responses provider had to *predict* its own
  `base_url` before resolving anything. Both mechanisms are deleted rather than
  moved. It also removes a precedence policy that needed three paragraphs of
  justification: a credential of the wrong kind can no longer shadow a usable one,
  because each provider only ever looks at sources of the kind it accepts.
- `resolve_credential` and `CredentialProvider.resolve` gained `require_kind`,
  which narrows the precedence chain to sources yielding that kind. Filtering
  rather than resolving-then-rejecting is the point: otherwise a subscription token
  in the store would hide a perfectly good `$OPENAI_API_KEY` and the API-key
  provider would refuse a credential it was standing next to.
- A provider handed a credential of the wrong kind now raises `AuthError` naming
  the sibling provider to use instead.
- The backend-neutral half of credential handling moved to `logpose.auth._common`
  (`Credential`, `CredentialProvider`, expiry normalisation, redaction), leaving
  `logpose.auth.claude_code` as only the Anthropic-specific half. Public names are
  unchanged and re-exported where they were; `Credential` gained an optional
  `account_id` for backends that name a tenant separately from the token.
- Tolerant tool-argument parsing moved to `logpose.providers._toolargs`, so the
  Chat Completions and Responses backends share one `UNPARSED_ARGUMENTS_KEY`.
  Consumer code special-casing that key now covers both.

- **`Agent(on_tool_call=...)`** — a gate consulted before each tool runs, so an
  embedder can put a permission prompt, a policy check, or a dry run in front of
  execution. It sees every requested call one at a time in wire order and
  entirely before the concurrent execution phase, so a gate that asks a human is
  never asked several things at once, and a call it blocks cannot have already
  run. Returning `None` allows the call; a `str` or `ToolGateResult` blocks it
  and is handed to the model in its place — use
  `ToolGateResult(..., is_error=False)` when the block is a redirection rather
  than a failure. Sync and async gates are both supported; a gate that raises
  ends the run rather than failing open.
- **OpenAI-compatible provider** (`openai-compat`). Drives any server exposing
  `POST /chat/completions` — llama.cpp, vLLM, Ollama, LM Studio, OpenAI, Kimi.
  Built on `httpx`, which logpose already depends on, so it adds no dependency
  and no optional extra. Always streams.
- **Docker Model Runner provider** (`docker`, alias `docker-models`) for local
  models: `Agent("docker")`. Defaults to Docker Desktop's host endpoint
  (`http://localhost:12434/engines/v1`, overridable with
  `$DOCKER_MODEL_RUNNER_URL`) and needs no credential. With no `model=`, it asks
  the runner for its first model on the first request, so constructing a
  provider still never touches the network. `$DOCKER_MODEL` pins one.
- Reasoning from local models is normalized whichever way it arrives — a
  `reasoning_content` delta, or `<think>…</think>` inlined in ordinary content —
  into `ThinkingDelta` events and a `ThinkingBlock`. The tag splitter handles
  tags straddling chunk boundaries; `parse_think_tags=False` turns it off.
- `examples/local_docker.py` — a runnable local-model example.
- **`discover_tools()`** — collects every `@tool` in a module or package, so a
  growing tool set no longer has to be hand-listed at the call site:
  `Agent("docker", tools=discover_tools("myapp.tools"))`. `Agent` is unchanged and
  the result is a plain list, so discovery composes with hand-written tools.
  A tool re-exported into a package `__init__` is returned once (deduplicated by
  object identity); two *different* tools sharing a name raise `LogposeError`
  naming both defining modules. Results are in traversal order rather than sorted,
  so appending a tool leaves the preceding request bytes untouched and does not
  disturb automatic prefix caching. Submodules named with a leading underscore are
  skipped without being imported, and a submodule that fails to import raises
  rather than being silently dropped.
- Project documentation: `CONTRIBUTING.md` (setup, the provider seam, test and
  PR conventions) and `SECURITY.md` (private reporting, and what does and does
  not count as a vulnerability in a library that handles provider credentials
  and runs caller-supplied tools).
- GitHub Actions CI: tests on Python 3.10–3.13, plus ruff, mypy, and a build job
  that installs the wheel standalone and asserts `import logpose` still pulls in
  no provider SDK.

### Fixed

- Codex model discovery now declares client version `0.159.0`. The previous
  `0.142.5` declaration restricted the subscription catalog to GPT-5.5 even
  for an account with newer models. Explicit `client_version=` overrides remain
  supported; the default inference model is unchanged.
- **Every subscription (OAuth) request failed with `429 rate_limit_error`.** Not
  a quota problem: Anthropic began rejecting subscription requests whose system
  prompt does not open with the Claude Code identity line, and the rejection is
  dressed as a rate limit — an empty `"message":"Error"` body and none of the
  `anthropic-ratelimit-*` headers a real limit carries. The same token, in the
  same second, is answered `200` with the line and `429` without it.
  `AnthropicProvider(compat_claude_code=...)` therefore now defaults to `None`,
  meaning "decide per credential": the identity line is prepended for OAuth and
  omitted for an API key. Pass `True` or `False` to force either way; `True`
  keeps its old meaning, so existing callers are unaffected. Behavior on the
  API-key path is unchanged.
- `redact` moved to `logpose.providers._redact` so a backend can reuse it
  without importing a sibling provider's SDK. It is still exported from
  `logpose.providers.anthropic` for compatibility.
- Corrected the repository URL in `pyproject.toml` and the changelog link
  refs, which pointed at a repository that does not exist.
- README install instructions pointed at `pip install logpose`, but that name
  belongs to an unrelated logging library on PyPI and would have installed the
  wrong package. Now installs from git; a distribution name is still to be
  chosen before publishing.
- README: the intro no longer claims v0.1 is Anthropic-only, the disclaimer
  anchor no longer depends on GitHub's emoji-anchor quirk, and there is a table
  of contents.

### Security

- The `docker` backend does not read `$OPENAI_API_KEY` (`api_key_env=None`): an
  ambient key must never be shipped to a server on localhost. The generic
  `openai-compat` backend still reads it, as callers expect.

### Notes

- Chat Completions differs from logpose's model in three ways the provider
  absorbs, so nothing above `logpose.providers` changed to add it: the single
  user message holding a turn's tool results is fanned out into one `tool`
  message per call; tool arguments stream as a JSON *string* in fragments keyed
  by `index` and are concatenated then parsed; and reasoning is not sent back,
  matching how OpenAI-style APIs work, since there is no signature to preserve.
- Tool arguments that are not valid JSON — routine from small local models — are
  passed through as an unexpected argument instead of raising, so schema
  validation fails into a tool error the model can retry rather than killing the
  run. A server that reports `finish_reason: "stop"` while still emitting tool
  calls is treated as `tool_use`, since trusting it would drop the calls.

## [0.1.0] - 2026-08-05

First release. logpose owns the agentic loop rather than wrapping a vendor
harness, so the message model, the events, and the tool API are the same
whichever backend is behind them.

### Added

- **The loop.** `Agent` drives a provider, executes tools, and terminates on
  `end_turn` / `refusal` / `max_tokens` / `stop_sequence`. Tools requested in one
  turn run concurrently and their results go back in a single user message;
  `pause_turn` is re-issued transparently; the `max_iterations` cap (default 25)
  raises `MaxIterationsError` with the partial conversation attached. A failing
  tool — or a call to a tool that does not exist — becomes an error tool result
  the model can read and adapt to, never an exception. An assistant turn with no
  content blocks (the shape of a pre-output `refusal`) is reported but never
  stored: providers reject an empty content array, so keeping it would break
  every later turn on the same `Conversation`.
- **`Agent.run` / `Agent.stream`.** `run` is implemented by draining `stream`, so
  there is exactly one loop implementation. `stream` yields `TextDelta`,
  `ThinkingDelta`, `TurnEnd`, `ToolCall`, `ToolResult`, and a terminal `RunEnd`
  carrying the same `RunResult` that `run` returns.
- **`Conversation`.** A mutable multi-turn history the loop appends to live, so a
  run that fails partway through leaves its partial history for inspection.
- **`@tool`.** Builds a `ToolDef` from an ordinary function: JSON Schema from the
  annotations, description from the docstring summary, per-parameter
  descriptions from a Google-style `Args:` block. Sync and `async` handlers both
  work (sync ones run in `asyncio.to_thread`). Arguments arrive validated and
  coerced. A decorated function stays callable from ordinary Python. Anything
  that would fail later as an opaque provider 400 raises `ToolSchemaError` at
  decoration time instead: `*args`, `**kwargs`, an unannotated parameter, a
  parameter whose name pydantic reserves (`model_config`, anything
  leading-underscore), and a tool name outside `[A-Za-z0-9_-]{1,128}`.
- **Provider-neutral message model.** `Message` with `TextBlock`,
  `ThinkingBlock`, `RedactedThinkingBlock`, `ToolUseBlock`, `ToolResultBlock`,
  and the opaque `RawBlock`; `Usage` aggregates field-wise across turns.
  Thinking-block signatures round-trip losslessly, which the Anthropic API
  requires. `RawBlock` preserves block types logpose does not model (server tool
  use, search results, code execution) verbatim, so an assistant turn always
  survives the `pause_turn` resend.
- **Provider seam.** `Provider`, `CompletionRequest`, `ToolSpec`, and the
  `ProviderEvent` union, plus a name-based registry (`register`, `resolve`,
  `known_providers`). Providers advertise tools but cannot execute them. The
  protocol requires `name` and `model_default`; an optional `max_tokens` is
  honoured when `Agent` was built without an explicit one, so a provider
  configured to cap output cost is not silently overridden. `Agent(extra=...)`
  reaches `CompletionRequest.extra`, the provider escape hatch for request
  options logpose does not model.
- **Anthropic provider.** Always streams via `AsyncAnthropic.messages.stream`.
  Adaptive thinking by default, `claude-opus-5`, `max_tokens=16000`, no sampling
  parameters unless you pass them. Maps every native stop reason into logpose's
  own, and never crashes the loop on an unknown one.
- **Claude Code subscription auth.** `CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_API_KEY`,
  and read-only discovery of the local Claude Code credential store (macOS
  Keychain, `~/.claude/.credentials.json`, or `$CLAUDE_CONFIG_DIR`). Expired
  OAuth tokens are refreshed in memory with single-flight locking that also
  covers the provider's lazy first resolution, so concurrent first requests
  share one keychain read and one refresh grant rather than replaying a
  single-use refresh token N times. The store is never written to. Subscription tokens outrank a stray `ANTHROPIC_API_KEY` so
  nobody gets silently billed per token.
- **Sync facade.** `SyncAgent`, `run_sync`, `stream_sync`, and `close_sync`. Each
  agent gets one private event loop on a daemon thread, reused across calls;
  `stream_sync` returns a real generator that preserves backpressure and cleans
  up on early `break`. Calling any of them from a running event loop raises
  `LogposeError` pointing at the async API.
- **Error hierarchy.** `LogposeError` with `AuthError`, `ProviderError` (carrying
  `status_code` and `retryable`), `MaxIterationsError`, `ToolSchemaError`, and
  `ToolExecutionError`.
- `examples/weather.py` — a runnable end-to-end example with subscription and
  BYOK variants.

### Security

- Credential values never appear in a log line, a `repr`, an exception message,
  or a **traceback** — anything that must reference one redacts it to a prefix
  plus a length. A gateway that echoes the presented credential in its error
  body is scrubbed out of both the raised `ProviderError` and the SDK exception
  chained as its `__cause__`, which every traceback renders; a client injected
  via `client=` is scrubbed from its live `api_key` / `auth_token` even though
  it never went through credential resolution. Tool-argument validation errors
  report the field path and message only, never the offending value.

### Notes

- Authenticating with a Claude Code subscription token against the raw Anthropic
  API is **not an officially supported integration** and depends on
  undocumented details that can change without notice. BYOK
  (`ANTHROPIC_API_KEY`) is the supported path. See the disclaimer in the README.
- `import logpose` imports no provider SDK, reads no credential, and makes no
  network call; backends are resolved by name and import lazily.

[Unreleased]: https://github.com/xdadwal/logpose/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/xdadwal/logpose/releases/tag/v0.3.1
[0.3.0]: https://github.com/xdadwal/logpose/releases/tag/v0.3.0
[0.2.0]: https://github.com/xdadwal/logpose/releases/tag/v0.2.0
[0.1.0]: https://github.com/xdadwal/logpose/releases/tag/v0.1.0
