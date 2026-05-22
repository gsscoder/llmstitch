# llmstitch → turumba_ai: Recommended Improvements

Status: Draft v1 (2026-05-18)
Author: Samson (via planning session 2026-05-18)
Companion to: [`PLAN.md`](./PLAN.md)
Upstream repo: https://github.com/bengeos/llmstitch (`main`, currently v0.1.4)

---

## 1. Purpose

`turumba_ai` (see [`PLAN.md`](./PLAN.md)) wraps [`llmstitch`](https://pypi.org/project/llmstitch/) as its provider-agnostic agent runtime, behind an internal `InferenceAgent` interface so we retain an escape hatch (PLAN §12, decision #14). This document audits llmstitch v0.1.4 against the engine's 12 hard requirements and itemises concrete upstream changes we want before — or shortly after — turumba_ai reaches each milestone.

The recommendations are pure upstream suggestions. They are **not** turumba_ai engineering tasks. They do, however, shape what our `InferenceAgent` wrapper has to absorb in the short term and what we can stop absorbing once llmstitch lands them.

## 2. Methodology

Surface read in the audit:
- `README.md`, `ARCHITECTURE.md`, `GUIDE.md`, `CHANGELOG.md`, `pyproject.toml`
- `src/llmstitch/agent.py` (391 lines), `tools.py` (358), `types.py` (221), `events.py` (176), `retry.py` (114), `errors.py` (23), `result.py` (44), `__init__.py` (93)
- `src/llmstitch/providers/base.py` (77), `anthropic.py` (231), `openai.py` (257), `groq.py` (61), `openrouter.py` (46)

The 12 requirements audited (from PLAN §3, §6, §8, §10, §11, §12, §15, §16):

1. Provider-agnostic Agent with BYOK per-run keys
2. Tool registration via `@tool` with tenant-scoped closures
3. EventBus hooks for iteration / tool / model / error events
4. Output modes: `structured` / `tool_calls_only` / `free_text`
5. Built-in per-run cost ceiling + per-iteration cap
6. Retry policy for transient provider errors
7. Token + cost accounting per run
8. Cancellation / wall-clock timeout
9. Statelessness per run
10. Async-friendly entry points
11. `Skill` abstraction mapping to `tenant_skill_versions`
12. Escape-hatch friendliness (stable public surface)

Result: requirements **3, 5, 6, 9, 10** are already well-covered. Requirements **1, 2, 4, 7, 8, 11, 12** have real gaps or sharp edges that warrant upstream changes.

## 3. Severity model

| Tier | Meaning |
|---|---|
| **P0** | Correctness bug; will produce wrong data or silent failure in turumba_ai's `skill_runner`. Fix before relying on llmstitch in production. |
| **P1** | API gap forcing awkward or unsafe workarounds in the engine wrapper. Worth landing before M4 (guardrails / BYOK). |
| **P2** | Observability or ergonomics gap for the audit pipeline. Worth landing before M7 (data lifecycle / audit browsing UI). |
| **P3** | Smaller polish — defaults, metadata fields, documentation, API stability signalling. Bundle into a single follow-up PR. |

---

## 4. P0 — Correctness bugs that will bite the engine in production

These three items are silent footguns for a multi-tenant orchestrator. Each one survives "the tests pass and a single-tenant demo works" yet produces wrong data or breaks observability under turumba_ai's actual usage shape.

### 4.1 `AgentResult.usage` aliases the live `UsageTally`

**Where:** `src/llmstitch/agent.py:360–368` — `_build_result` assigns `usage=self.usage` directly. `UsageTally` (`types.py:148–206`) is a mutable dataclass.

**Failure mode:** An audit pipeline that stashes `result.usage` after `Agent.run()` and then runs the same `Agent` instance again sees its stored object mutate. The `ai_runs.input_tokens` / `output_tokens` / `latency_ms` rows for run N silently take on the cumulative numbers as of run N+1, N+2, …

**Why it matters for turumba_ai:** PLAN §15.1 has the `audit_writer` worker consuming `ai.audit.run_completed` events and writing `ai_runs` rows. If our publisher captures `result.usage` by reference and the `Agent` is reused, every audit row is corrupted. Our "build a fresh `Agent` per run" rule (see §4.3 and §6.5 below) currently masks this — but the library should not require that rule for correctness, and we should not rely on developer discipline to dodge a one-line library bug.

**Suggested fix in llmstitch:**
```python
# agent.py — in _build_result
return AgentResult(
    messages=list(messages),                       # already copied
    usage=dataclasses.replace(self.usage),          # snapshot, not alias
    cost=self.cost(),
    stopped=stop_reason,
)
```
A `UsageTally.snapshot()` method that returns a copy reads cleaner at call sites.

---

### 4.2 `asyncio.CancelledError` produces no `AgentStopped` event

**Where:** `src/llmstitch/agent.py:94–96, 335–342` (`_emit_stopped_for` catches `Exception`, not `BaseException`). `events.py:30` defines `StopReason = Literal["complete", "max_iterations", "cost_ceiling", "error"]`.

**Failure mode:** If `Agent.run()` is cancelled — by a stale-job sweeper, by a wall-clock timeout (§4.7), by RabbitMQ consumer shutdown, by SIGTERM-driven graceful drain — `asyncio.CancelledError` (a `BaseException`) propagates through `_run_loop` without triggering a terminal event. The EventBus stream never closes; subscribers that own audit state never see a "this run ended" signal.

**Why it matters for turumba_ai:** PLAN §8.5 has the stale-job sweeper marking jobs stuck in `running` longer than `10 × p99_latency` as `failed_orphaned`. PLAN §15.1 routes audit through `ai.audit.run_completed`. If a slow run is preempted and llmstitch emits no terminal event, the engine has to invent one — duplicating logic that should live in the library.

**Suggested fix in llmstitch:**
```python
# events.py
StopReason = Literal["complete", "max_iterations", "cost_ceiling", "error", "cancelled"]

# agent.py — extend _emit_stopped_for
def _emit_stopped_for(self, exc: BaseException | None) -> None:
    if isinstance(exc, asyncio.CancelledError):
        self._bus.publish(AgentStopped(stop_reason="cancelled", error=None))
        return
    # existing branches…
```
Catch `BaseException` in `_run_loop`, emit the stopped event, and re-raise. Do not swallow.

---

### 4.3 `ModelRequestSent` / `ModelResponseReceived` events ship raw message lists to every bus subscriber

**Where:** `src/llmstitch/events.py:44–47` (`ModelRequestSent(turn, messages)`), emitted at `agent.py:88, 119, 190`. Same shape for `ModelResponseReceived` (`agent.py:90, 129, 200`).

**Failure mode:** Tool results in those messages can embed anything a tool returned — contact PII, credentials retrieved by a tool that pulls from a secret store, raw provider responses, internal IDs. Every EventBus subscriber sees the full payload. A naïve audit publisher that forwards `ModelRequestSent` events to RabbitMQ publishes all of it.

**Why it matters for turumba_ai:** This is the single biggest landmine relative to PLAN §16 ("Audit replay", "Error-message isolation", "Tenant isolation"). The platform's security model promises that verbatim provider text is visible only to the tenant's admin via the audit UI, and that downstream `ai.results.*` consumers see only sanitised `error_code` taxonomy. llmstitch's current event payload undermines that promise at the source — before any redaction has had a chance to run.

**Suggested fix in llmstitch** (two parts):

1. **Document the risk loudly** in `GUIDE.md` §5.8 ("Subscribing to the EventBus"):

   > `ModelRequestSent` / `ModelResponseReceived` events contain the full message list, including tool results. If you forward these events to an external system, redact them first.

2. **Add a redactor hook** so consumers can centralise sanitisation in one place rather than at every subscriber:
   ```python
   # agent.py
   redactor: Callable[[Event], Event] | None = None

   # events.py — EventBus.publish
   def publish(self, event: Event) -> None:
       if self._redactor:
           event = self._redactor(event)
       # existing dispatch…
   ```
   turumba_ai's `Audit Publisher` (PLAN §6, row 8) registers a redactor that replaces `messages=` with hashes / structural summaries before the event ever reaches a subscriber, then writes the un-redacted version to `ai_runs.rendered_*` columns inside the engine process only.

---

## 5. P1 — API gaps that force awkward workarounds in the engine wrapper

### 5.1 No per-run provider override (BYOK lifecycle)

**Where:** `src/llmstitch/agent.py:42–57` — `Agent` is a `@dataclass` holding a single `provider: ProviderAdapter` instance constructed at agent-build time. Adapters cache `api_key` inside their async client (`anthropic.py:31–34`, `openai.py:31–34`, `p_groq.py:22–28`, `openrouter.py:24–46`).

**Engine impact:** PLAN §10 requires the Provider Factory to (a) call `APC-BE-004 /provider-connections/{id}/decrypted-key` per run, (b) hold the decrypted key in worker memory only for the run duration, (c) never persist or log it. With today's surface, the only way to honour (b) is to rebuild a fresh `Agent` per job. The build is cheap, but the verbosity is real and the failure mode of "forget to rebuild" is silent cross-tenant key reuse.

**Suggested fix in llmstitch:** add a clone helper that takes a fresh provider and zeroes the `UsageTally`:
```python
# agent.py
def with_provider(self, provider: ProviderAdapter) -> Agent:
    return dataclasses.replace(self, provider=provider, usage=UsageTally())
```
Or accept `provider_override=` on `run()` / `run_with_result()` directly. `dataclasses.replace` is already idiomatic given the dataclass shape. Document the "build adapter per request" pattern in `GUIDE.md` as the BYOK idiom; it is not currently documented.

---

### 5.2 No first-class hidden / bound tool args (tenant scoping)

**Where:** `src/llmstitch/tools.py:155–182` (`@tool` decorator), `132–152` (`Tool` dataclass), `95–129` (`build_schema`).

**Failure mode:** Tools today expose their full signature to the model via `input_schema`. To inject a fixed `tenant_id`, you have to:
1. Wrap the function with `functools.partial(fn, tenant_id="acct_123")`, and
2. Manually rewrite `input_schema["properties"]` and `input_schema["required"]` to strip `tenant_id`.

If you forget step 2, the model sees `tenant_id` as a callable argument and can attempt to spoof it. If you forget step 1, the tool runs with no scope. The two failure modes are independent; both are silent under tests that only check the happy path.

**Engine impact:** PLAN §6 (Tool Registry: "only enabled_tools exposed to agent") and PLAN §16 ("tools enforce scoping server-side") both depend on this being a single mechanical motion, not two error-prone steps. The current shape is exactly the kind of thing an engine team forgets once, ships, and leaks cross-tenant.

**Suggested fix in llmstitch:** add `hidden_params=` to `@tool` and a `Tool.with_bound(**kwargs)` method that returns a new `Tool` with both the partial applied and the schema fields stripped, in one atomic call:
```python
# example downstream usage
@tool(hidden_params={"tenant_id"})
def fetch_contact(tenant_id: str, contact_id: str) -> Contact: ...

# at run time, inside the Tool Registry binding step
registry.register(fetch_contact.with_bound(tenant_id="acct_123"))
```
The schema generator already knows the parameter names; this is purely additive.

---

### 5.3 No output-mode enforcement hook

**Where:** `src/llmstitch/agent.py` (the main loop). `README.md` line 203 and `ARCHITECTURE.md:404` both mark structured output as roadmap. Today the loop terminates when the assistant produces a message with no `ToolUseBlock`; the caller inspects `result.text` or `result.messages` after the fact.

**Failure mode:** turumba_ai (PLAN §8.3) needs three terminal predicates:
- `structured` → final assistant message must parse against a JSON Schema, else status = `failed`.
- `tool_calls_only` → ≥1 successful tool call must have occurred, else `failed`.
- `free_text` → final assistant message must be non-empty, else `failed`.

Built outside llmstitch, all three live in our wrapper. That's fine for `free_text` but irritating for `structured` because we lose the ability to *retry within the same run* when the JSON is malformed — the loop has already terminated.

**Suggested fix in llmstitch:** a single hook covers all three plus the malformed-JSON retry case:
```python
# agent.py
TerminalDecision = Literal["continue", "succeed", "fail"]
terminal_predicate: Callable[[list[Message], UsageTally], TerminalDecision] | None = None
```
Called after each assistant turn. `"continue"` injects a synthetic user message (caller-provided) and re-enters the loop; `"succeed"` and `"fail"` terminate with the corresponding `StopReason`. Layering a `response_schema=` validator on top of this hook is straightforward and can be done in turumba_ai without further upstream changes.

---

### 5.4 No wall-clock timeout on `Agent.run()`

**Where:** `src/llmstitch/agent.py:42–57`. Tool timeout exists (`tool_timeout: float | None = 30.0`, enforced in `tools.py:259` via `asyncio.wait_for`) — but the LLM call itself can hang indefinitely. The retry policy will reset on `Retry-After` headers (`retry.py:47–70`), so a provider with cooperative-but-slow throttling can keep llmstitch busy for hours.

**Engine impact:** PLAN §8.5 sets the stale-job sweeper threshold at `10 × p99_latency`. If individual runs have no upper bound, "p99 latency" itself is unbounded and the sweeper threshold becomes meaningless.

**Suggested fix in llmstitch:** add `wall_clock_timeout: float | None = None` on `Agent`. Internally wrap `_run_loop` with `asyncio.timeout()`. On timeout, emit `AgentStopped(stop_reason="cancelled")` (requires §4.2 above) and raise. Composes with `tool_timeout` — the inner timeout fires first, the outer is the hard ceiling.

---

## 6. P2 — Observability gaps for the audit pipeline

### 6.1 No `RetryAttempted` event on the bus

**Where:** `src/llmstitch/retry.py:44` exposes `RetryPolicy.on_retry` as a callback; `agent.py:382–385` increments `UsageTally.retries` via `_instrumented_policy`. The EventBus stays silent.

**Engine impact:** PLAN §15.1 routes audit through `ai.audit.run_completed`. Our audit rows want a `provider_retries` count broken down by attempt + delay + exception class so we can spot provider flakiness without scraping logs. With the current shape, we know retries happened (`usage.retries`) but not when or why.

**Suggested fix in llmstitch:**
```python
# events.py
@dataclass(frozen=True)
class RetryAttempted(Event):
    turn: int
    attempt: int
    delay: float
    exc_type: str       # already-stringified, not the live exception
    exc_message: str    # avoid pickling SDK exception objects over RabbitMQ
```
Emit from the wrapped `_instrumented_policy` before each `await asyncio.sleep(delay)`.

---

### 6.2 `bus.stream()` is per-run; document the long-lived consumer pattern

**Where:** `src/llmstitch/events.py:142–156` — `bus.stream()` terminates after one `AgentStopped`.

**Engine impact:** PLAN's `skill_runner` worker runs many jobs through a single async loop. The right primitive is `bus.subscribe(callback)`, not `bus.stream()`. The README's quickstart example uses `stream()`, which sets the wrong expectation for server authors.

**Suggested fix in llmstitch:** add a `GUIDE.md` paragraph:

> `bus.stream()` is designed for a single run — it terminates after the run's `AgentStopped`. For long-lived consumers (workers, audit forwarders), use `bus.subscribe(callback)` and keep one bus across runs.

No code change required.

---

### 6.3 Per-run `UsageTally` semantics need to be a documented contract

**Where:** `src/llmstitch/types.py:148–206`. `UsageTally` accumulates across an `Agent`'s lifetime; concurrent reuse is explicitly warned against at `types.py:154–157`.

**Engine impact:** Combined with §4.1 (live-alias bug), the safe pattern for turumba_ai is: build a fresh `Agent` per run, *or* snapshot `UsageTally` before/after and diff. The README's pattern of "construct an agent at module top level and call `run` repeatedly" misleads server authors.

**Suggested fix in llmstitch:**
1. README quickstart should show per-request `Agent` construction (mirroring HTTP-handler idiom).
2. Add `Agent.fresh()` returning a clone with `usage=UsageTally()` — explicit single-line idiom callers can reach for.

---

## 7. P3 — Smaller polish, group into one follow-up PR

### 7.1 Default `Pricing(1.00, 2.00)` is a placeholder

**Where:** `src/llmstitch/agent.py:52–54` — default `pricing` field constructs a `Pricing(1.00, 2.00)` (USD per million tokens) that silently produces wrong cost numbers if the caller does not override it.

**Engine impact:** PLAN §11 ("Cost recorded against daily counter") and PLAN §20 open question #8 ("how do we handle provider price changes mid-month") both want a real source of truth for prices. Today, that source lives in turumba_ai. It would be cheaper to maintain it once in llmstitch.

**Suggested fix in llmstitch:** ship a `pricing_table.py` keyed on `(provider, model)` with current public prices and a `Pricing.for_model("anthropic", "claude-sonnet-4-6")` helper. Either remove the default `Pricing(...)` (force callers to specify) or have it raise on use with a clear message pointing at `Pricing.for_model`.

---

### 7.2 `Skill` carries no external metadata

**Where:** `src/llmstitch/tools.py:302–358`.

**Engine impact:** turumba_ai's `tenant_skill_versions` row has `id`, `version_number`, `tenant_id`, etc. (PLAN §5.1). The clean mapping today is to wrap `Skill` externally — fine, and the PLAN already plans for it. A tiny additive change would let those IDs travel through EventBus payloads for free, which the audit pipeline finds useful.

**Suggested fix in llmstitch:** `Skill.metadata: dict[str, Any] | None = None`, untouched by `extend()` and `into_registry()`. Tenant-side adapters carry whatever IDs they want.

---

### 7.3 API stability matrix

**Where:** `pyproject.toml:17` — `Development Status :: 3 - Alpha`. CHANGELOG records three breaking changes between 0.1.0 and 0.1.4.

**Engine impact:** PLAN §12 decision #14 ("Wrapped behind internal `InferenceAgent` (escape hatch)") is the right defense, but the wrapper is only as stable as the surface it depends on. llmstitch's `agent.py` has helper methods (`_apply_response`, `_normalize_prompt`, `_provider_kwargs`) that look like extension points but are documented as internal seams. A wrapper author who reads the comment at `agent.py:108` could reasonably believe they may subclass and override these.

**Suggested fix in llmstitch:** publish a "stable vs. internal" matrix in `ARCHITECTURE.md`:
- **Stable, follows SemVer**: `Agent`, `ProviderAdapter`, `Tool`, `Skill`, `EventBus`, event dataclasses, `RetryPolicy`, `Pricing`, `UsageTally`, `CompletionResponse`.
- **Internal, may change in any minor**: `_apply_response`, `_normalize_prompt`, `_provider_kwargs`, `_run_loop`, `_emit_stopped_for`, `_instrumented_policy`, `_check_cost_ceiling`, `_build_result`.

Bump to 0.2.0 beta once §4 + §5 land.

---

## 8. Cross-cutting concerns

Not bugs — just facts to bake into turumba_ai's wrapper.

- **No `pydantic` dependency anywhere in llmstitch** (`pyproject.toml:28`, plain `@dataclass` throughout). No conflict with FastAPI 0.115+'s pydantic v2. Do not request pydantic in the library upstream.
- **Streaming responses are not retried** (`retry.py:3–5`). PLAN's queue-only design (decision #3) means the engine should default to non-streaming `run_with_result` everywhere. State this explicitly in the `InferenceAgent` wrapper.
- **Adapters are not re-exported from the top level** (`ARCHITECTURE.md:215–216`) — by design, for lazy imports. Provider Factory imports each adapter module by name.
- **Subscriber exceptions become `RuntimeWarning`** (`events.py:131–139`) — silent in production by default. Engine's audit publisher should wrap its callback to log/page on raise. Suggest `warnings.filterwarnings("error", category=RuntimeWarning)` in dev environments.
- **No thread-safety**. `UsageTally`, `ToolRegistry`, `EventBus._subscribers`, `EventBus._streams` — all plain `list`/`dict`. Workers must keep one `Agent` per coroutine. Document this in turumba_ai's `InferenceAgent` contract.
- **OpenRouter token counts may not be reliable** for downstream provider billing reconciliation. OpenRouter aggregates many models; rely on OpenRouter's billing API as the source of truth for that adapter, not the per-run `UsageTally`.
- **`OpenAIAdapter.stream` sets `stream_options={"include_usage": True}`** (`openai.py:174`) — required for token counts on the final chunk. OpenAI-compatible endpoints that ignore this will produce `None` usage and disable the cost ceiling. Affects OpenRouter and any future compat gateways.

---

## 9. Filing roadmap mapped to turumba_ai milestones

If we chunk these into upstream issues against `bengeos/llmstitch`, the priority order tracks PLAN §18 milestones.

| Upstream issue (proposed) | turumba_ai milestone gated | Tier |
|---|---|---|
| `Lifecycle event fidelity` — snapshot `UsageTally` in `AgentResult` (§4.1), emit `AgentStopped` on cancellation (§4.2), `wall_clock_timeout` on `Agent` (§5.4) | M1 (proves core loop + audit decoupling) | P0 + P1 |
| `Audit-pipeline-friendly EventBus` — redactor hook on `ModelRequestSent` payload (§4.3), `RetryAttempted` event (§6.1), docs for long-lived consumers (§6.2), per-run usage contract (§6.3) | M1 (audit publisher) | P0 + P2 |
| `Per-run provider override` — `Agent.with_provider` or `provider_override=` on `run()` (§5.1) | M3 (BYOK consumption) | P1 |
| `First-class hidden tool params` — `hidden_params=` on `@tool`, `Tool.with_bound()` (§5.2) | M4 (guardrails) | P1 |
| `Terminal predicate hook for output modes` (§5.3) | M4 (output validation, §8.3 of PLAN) | P1 |
| `Pricing table + helper` (§7.1) | M4 (budgets) | P3 |
| `Skill metadata + stability matrix` (§7.2 + §7.3) | M2 (skills CRUD), M8 (authoring UI) | P3 |

The two sharpest items are **§4.3 (event content leakage)** and **§5.2 (hidden tool params)**. Both are security-grade: §4.3 protects the PLAN §16 isolation promise at source; §5.2 makes the PLAN §16 "tools enforce scoping server-side" guarantee a single mechanical motion instead of two error-prone steps.

The rest are ergonomic — turumba_ai's `InferenceAgent` wrapper can absorb them today, and each upstream landing lets the wrapper shed a corresponding shim.

## 10. Next step

If we want to drive these upstream:
1. Open one tracking issue on `bengeos/llmstitch` linking back to this document.
2. Fan out into the seven sub-issues from the table above, in priority order.
3. Land §4 (P0) before turumba_ai M1 ships, so the engine never depends on the buggy behaviours in §4.1–§4.3.
4. Re-audit at the start of M4 to see how many P1 items have landed; absorb whichever haven't into the wrapper for that milestone only.

If we want to absorb everything in the wrapper indefinitely instead: the wrapper grows by ~200–300 lines (event redaction, per-run agent builder, schema-stripping tool binder, terminal-predicate loop driver, wall-clock timeout). All of it isolatable behind `InferenceAgent`, all of it deletable once upstream lands the equivalent change. That is the de-risked path implied by PLAN decision #14.
