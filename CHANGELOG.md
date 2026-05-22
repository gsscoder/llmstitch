# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-05-22

This release hardens the agent loop and event pipeline for multi-tenant orchestrators. It is **additive** — the only contract change is a bugfix (usage snapshots, below) and new `StopReason` members.

### Added
- **Run correlation (`run_id`).** Every event dataclass and `AgentResult` now carry `run_id: str`. Each entry point (`run`, `run_stream`, `run_with_result`, `run_stream_with_result`) accepts `run_id: str | None = None` — pass your own (e.g. a job id) or one is generated (`uuid4().hex`). It is stamped on every event at a single `_emit` chokepoint, so a long-lived `EventBus` shared across many runs can de-multiplex by `event.run_id`.
- **`wall_clock_timeout`.** New `Agent.wall_clock_timeout: float | None = None` (seconds) bounds the non-streaming run via `asyncio.wait_for`. On expiry, `run()` raises `TimeoutError` and `run_with_result()` returns `stop_reason="timeout"`; both emit a terminal `AgentStopped(stop_reason="timeout")`. Composes with `tool_timeout` (the inner per-tool timeout fires first). Streaming is not bounded.
- **Cancellation is observable.** `StopReason` gains `"cancelled"` and `"timeout"`. When a run is cancelled, every entry point emits a terminal `AgentStopped(stop_reason="cancelled")` and re-raises `CancelledError` (never swallowed, including by the `*_with_result` variants).
- **`RetryAttemptEvent`.** New bus event `RetryAttemptEvent(turn, attempt, delay, exc_type, exc_message, run_id)` emitted before each retry backoff sleep (non-streaming runs only). The exception is stringified — no live SDK exception is placed on the bus.
- **Per-run clone helpers.** `Agent.fresh()` returns a clone with a zeroed `UsageTally`; `Agent.with_provider(provider, *, tools=None, event_bus=None)` clones bound to a new provider (the BYOK idiom) with zeroed usage and optional registry / bus overrides.
- **Hidden / bound tool params.** `@tool(hidden_params={...})` strips those parameters from the generated `input_schema` (the model never sees them and can't spoof them). `Tool.with_bound(**kwargs)` returns a new tool with the values bound (`functools.partial`, preserving `is_async`). `ToolRegistry.register()` now raises if a registered tool still has unbound hidden params — fail fast at setup, not at first model call.
- **`Skill.metadata`.** New optional `metadata: dict[str, Any] | None = None` on `Skill` (functional and class-style), for carrying external IDs. Not merged by `extend()`.
- **`UsageTally.snapshot()`** returns a detached copy of the tally.
- **API-stability matrix.** `ARCHITECTURE.md` §9 documents the stable (SemVer) vs. internal surface.
- New public export: `RetryAttemptEvent`.

### Fixed
- **`AgentResult.usage` and `UsageUpdated.usage` no longer alias the live tally.** Both are now snapshots, so capturing usage and then reusing the same `Agent` for another run no longer mutates the captured value. (Behavior change: code that relied on the alias updating after capture — a bug — will now see frozen values.)

### Changed
- `Development Status` bumped from `3 - Alpha` to `4 - Beta`.

### Notes
- **Event redaction stays the consumer's job.** `ModelRequestSent` / `ModelResponseReceived` carry full message/response content; `EventBus` is a pure fan-out hub and does not transform events. Redact at your subscriber before forwarding off-process (documented in `GUIDE.md` §5.8).
- Terminal `cancelled` / `timeout` events are emitted at the entry-point boundary, not inside `_run_loop`, because only the boundary can distinguish an external cancel from a wall-clock expiry.
- The full v0.1.4 test suite passes unchanged; new feature, edge-case, and use-case scenario tests cover the additions (multi-tenant shared-bus demux, BYOK isolation, tenant-scoped tools, audit-row capture, stale-job cancellation, nested agents).

## [0.1.4] - 2026-04-22

### Added
- **EventBus / observability.** New `llmstitch.events` module with frozen event dataclasses (`AgentStarted`, `TurnStarted`, `ModelRequestSent`, `ModelResponseReceived`, `ToolExecutionStarted`, `ToolExecutionCompleted`, `UsageUpdated`, `AgentStopped`) and an `EventBus` that supports both synchronous subscribers (`bus.subscribe(cb)`) and SSE-style async iteration (`async for event in bus.stream(): ...`). `Agent` gains an optional `event_bus: EventBus | None = None` field; when `None`, emission is a no-op with zero overhead. Events are emitted at run start, turn start, before/after each provider call, before/after each tool call, on usage delta, and on run stop (with `stop_reason`). Events flow through the bus only — they are **not** interleaved into the `AsyncIterator[StreamEvent]` returned by `Agent.run_stream()`; subscribe to the bus to observe a streaming run.
- **Non-raising `run_with_result()` and cost ceiling.** New `AgentResult` dataclass (`messages`, `text`, `stop_reason`, `turns`, `usage`, `cost`, `error`) with `stop_reason: Literal["complete", "max_iterations", "cost_ceiling", "error"]`. New `Agent.run_with_result(prompt) -> AgentResult` never raises — it catches `MaxIterationsExceeded`, `CostCeilingExceeded`, and vendor errors into the result. New `Agent.run_stream_with_result(prompt)` yields `StreamEvent`s and ends with an `AgentResultEvent` carrying the final `AgentResult`. New `cost_ceiling: float | None = None` field on `Agent`; after each provider-reported usage is folded into the tally, the running cost is computed against `self.pricing` and `CostCeilingExceeded(spent, ceiling)` is raised if exceeded. The check runs outside the retry wrapper, so retries are not double-charged.
- **`CostCeilingExceeded` exception** (new `llmstitch.errors` module). `MaxIterationsExceeded` now lives in the same module and is re-exported from `llmstitch.agent` for backwards compatibility.
- **Tool concurrency flags.** `Tool` and the `@tool` decorator accept `is_read_only: bool = False` and `is_concurrency_safe: bool = True`. `ToolRegistry.run` inspects the batch: if every resolved tool is concurrency-safe, it fans out with `asyncio.gather` (current behavior); otherwise it runs sequentially preserving input order. Unknown tools are treated as unsafe for the concurrency decision. `ToolRegistry.run` also accepts optional `on_start` / `on_complete` hooks used by `Agent` to emit tool events. `ToolRegistry.read_only_subset() -> ToolRegistry` returns a new registry containing only tools with `is_read_only=True` (sharing the underlying `Tool` instances).
- New public exports: `EventBus`, `Event`, `AgentStarted`, `TurnStarted`, `ModelRequestSent`, `ModelResponseReceived`, `ToolExecutionStarted`, `ToolExecutionCompleted`, `UsageUpdated`, `AgentStopped`, `AgentResultEvent`, `AgentResult`, `CostCeilingExceeded`.

### Notes
- `Agent.run()`, `Agent.run_stream()`, and `Agent.run_sync()` continue to raise on `MaxIterationsExceeded` and `CostCeilingExceeded` — the new result-returning variants are additive and opt-in.
- Because the library has no built-in per-model rate table, cost-ceiling enforcement requires you to pass `pricing=Pricing(...)`; the placeholder default (`$1/$2` per 1M tokens) will still trigger the ceiling, but against placeholder numbers.
- Tool flag defaults (`is_read_only=False`, `is_concurrency_safe=True`) preserve v0.1.3 behavior for every existing tool — the full v0.1.3 test suite (95 tests) passes unchanged.

## [0.1.3] - 2026-04-22

### Added
- **Retries / backoff.** New `RetryPolicy` + `RetryAttempt` dataclasses and a `retry_call` helper in `llmstitch.retry`. `Agent` gains a `retry_policy: RetryPolicy | None = None` field; when set, `Agent.run` wraps each `provider.complete(...)` call with exponential backoff (with jitter) and honors `Retry-After` headers. Each adapter exposes `default_retryable()` returning its vendor's transient error classes (rate-limit / timeout / connection / 5xx) so users can wire up a sensible policy in one line: `RetryPolicy(retry_on=AnthropicAdapter.default_retryable(), max_attempts=3)`. Non-retryable exceptions pass through unchanged.
- **Token counting.** New `TokenCount` dataclass and `ProviderAdapter.count_tokens(...)` method (async). `AnthropicAdapter` implements it via `client.messages.count_tokens`; `GeminiAdapter` via `client.aio.models.count_tokens`. `Agent.count_tokens(prompt)` forwards with the agent's system prompt + registered tools. `OpenAIAdapter`, `GroqAdapter`, and `OpenRouterAdapter` inherit the base implementation that raises `NotImplementedError` — we don't estimate with third-party tokenizers that may disagree with the provider's own count.
- **Agent usage tracking.** New `UsageTally` dataclass and an `Agent.usage` field that accumulates across the agent's lifetime. Tracks tokens (`input_tokens`, `output_tokens`, `turns`, `total_tokens`), call activity (`api_calls`, `retries`), and exposes `record_call()` / `record_retry()` / `add()` / `reset()`. Fed by `Agent.run` (bumps `api_calls` per `provider.complete(...)` invocation and `retries` via an auto-wrapped `on_retry` that preserves the user's callback) and `Agent.run_stream` (bumps `api_calls` per stream; streams are not retried). On a successful run with usage-reporting providers, `api_calls == turns + retries`. Not safe for concurrent use on the same agent — same constraint as the run loop itself.
- **Pricing / cost helpers.** New `Pricing` dataclass (`input_per_mtok`, `output_per_mtok` — USD per 1M tokens, matching vendor rate cards) and `Cost` dataclass (`input_cost`, `output_cost`, `total` property). `UsageTally.cost(pricing)` returns a `Cost` breakdown; `Agent` gains a `pricing: Pricing` field (default `Pricing(1.00, 2.00)` — a placeholder, not any real model's rates) and an `Agent.cost()` method that prices the current usage against it. Pass `pricing=Pricing(...)` to the `Agent` constructor for real vendor rates. No built-in per-model rate table — prices change and we don't want a stale source of truth in the library.
- New public exports: `RetryPolicy`, `RetryAttempt`, `TokenCount`, `UsageTally`, `Pricing`, `Cost`.

### Changed
- **Internal:** extracted `_normalize_prompt`, `_provider_kwargs`, `_apply_response` helpers from `Agent.run` / `Agent.run_stream` to remove duplication. `run()` is now 20 lines and `run_stream()` is 29 lines (down from 41 and 44). `count_tokens()` picks up `_normalize_prompt` for free. No behavior change; all public APIs and the full test suite (95 tests) unchanged.

### Notes
- Retries apply to `Agent.run` / `provider.complete(...)` only. Streaming is not retried in v0.1.3: deltas may already have been yielded to the caller before an error surfaces, with no safe way to roll them back. `Agent.run_stream` remains unchanged.
- Gemini's `count_tokens` endpoint takes `contents` only — it does not accept tool declarations or a system instruction, so tokens those contribute are not reflected in the returned count. This is a vendor limitation.

## [0.1.2] - 2026-04-21

### Added
- `OpenRouterAdapter` (`llmstitch.providers.openrouter`) for the OpenRouter API. OpenRouter speaks the OpenAI Chat Completions wire format, so the adapter subclasses `OpenAIAdapter` and only overrides `__init__` to point the `openai` SDK at `https://openrouter.ai/api/v1`, read `OPENROUTER_API_KEY`, and pass optional `HTTP-Referer` / `X-Title` ranking headers. Enabled via the new `llmstitch[openrouter]` extra (reuses `openai>=1.50`; no new SDK dependency) and rolled into `llmstitch[all]`.
- **Streaming.** `ProviderAdapter.stream()` is now implemented on `AnthropicAdapter`, `OpenAIAdapter`, `GeminiAdapter` (and inherited by `GroqAdapter` / `OpenRouterAdapter`), yielding a sequence of `StreamEvent`s — `TextDelta`, `ToolUseStart` / `ToolUseDelta` / `ToolUseStop`, `MessageStop`, and a terminal `StreamDone(CompletionResponse)`. New `Agent.run_stream(prompt)` drives the model → tool → model loop incrementally, yielding events per model turn and running tools silently between turns.
- New public types exported from `llmstitch`: `TextDelta`, `ToolUseStart`, `ToolUseDelta`, `ToolUseStop`, `MessageStop`, `StreamDone`, `StreamEvent`.
- `ARCHITECTURE.md` — contributor-facing walkthrough of the request pipeline, adapter contract, streaming event model, and release flow.
- `examples/streaming.py`, `examples/providers_gallery.py`, `examples/parallel_tools.py`, `examples/async_and_timeout.py` — runnable end-to-end examples for the new streaming surface and pre-existing behaviors.

### Changed
- **Breaking (but safe):** `ProviderAdapter.stream` signature changed from `AsyncIterator[CompletionResponse]` to `AsyncIterator[StreamEvent]`. The prior signature only ever raised `NotImplementedError`, so no working caller can depend on it.
- CI workflow installs the `openrouter` extra alongside the other adapters.
- `tests/conftest.py` `FakeAdapter` now implements `stream()` — by default it auto-decomposes scripted `CompletionResponse`s into a plausible event sequence; pass `stream_scripts=` to script specific event orderings.

## [0.1.1] - 2026-04-21

### Added
- `GroqAdapter` (`llmstitch.providers.groq`) for the Groq Chat Completions API. Subclasses `OpenAIAdapter` since the wire format is identical; only the client construction differs. Enabled via the new `llmstitch[groq]` extra (depends on `groq>=0.9`) and rolled into `llmstitch[all]`.

### Changed
- CI workflow (`.github/workflows/ci.yml`) now runs on pull requests only (the `push: main` trigger was redundant with PR runs) and installs the `groq` extra alongside the other adapters.

## [0.1.0] - 2026-04-21

### Added
- Core types: `Message`, `TextBlock`, `ToolUseBlock`, `ToolResultBlock`, `ToolDefinition`, `CompletionResponse`.
- `@tool` decorator with automatic JSON-Schema generation from Python type hints (`Optional`, `Literal`, defaults, async).
- `ToolRegistry` with concurrent tool execution, order preservation, per-call timeout, and exception capture.
- `Skill` primitive with functional and class-style construction plus `.extend()` for prompt/tool merging.
- `Agent` run loop (`run` / `run_sync`) with configurable `max_iterations` and tool timeout.
- `ProviderAdapter` ABC and three adapters — `AnthropicAdapter`, `OpenAIAdapter`, `GeminiAdapter` — each with lazy SDK imports.
- `py.typed` marker for PEP 561.
- GitHub Actions CI (lint + mypy + pytest on Python 3.10–3.13) and release workflow (PyPI Trusted Publishing on tag).

### Known limitations
- `stream()` raises `NotImplementedError` on every adapter; streaming support lands in v0.2.0.
- No retry/backoff, token counting helpers, or structured-output helpers yet — see `plan.md` for the roadmap.
