# llmstitch — Platform-grade evolution plan

Calibrated against the v0.1.4 source. Phase 1 (target v0.2.0) detailed
below; Phase 2 / 3 sketched at the end.

## What v0.1.4 already gives you

| Theme | Status | Evidence |
|---|---|---|
| 4 — Multi-tenant isolation | **mostly done** | `Agent` is fully parameterized, no module-level state, `UsageTally`/`Pricing`/`EventBus` all instance-scoped (`agent.py:42-57`). Missing: documented concurrency model, `client`-injection on adapters. |
| 5 — Observability | **flat version done** | `EventBus` with sync subscribe + async `stream()`, eight frozen events (`events.py`). Missing: span/parent IDs, hierarchy, OTel exporter. |
| 6 — Budget | **single-agent done** | `cost_ceiling` mid-run check (`agent.py:312`), `CostCeilingExceeded(spent, ceiling)`. Missing: shared `Budget` across nested agents, `estimate()`. |
| 7 — Structured streaming | **per-turn done** | `TextDelta`, `ToolUseStart/Delta/Stop`, `MessageStop`, `StreamDone`. Missing: in-stream `tool_start`/`tool_end`/`handoff`/`error`/`usage`, multi-agent merge. |
| 8 — Tool sandboxing | **flags only** | `is_read_only`, `is_concurrency_safe`. No `ToolExecutor` interface. |
| `run_with_result` | **done** | `result.py`. Already covers the "non-raising" half of HIL. |

Themes **1, 2, 3, 9, 10, 11, 12, 13, 14** are ~zero today.

## Phase 1 (target: v0.2.0, breaking) — in detail

Each item: **Problem** → **Proposed API** → **Files** → **Breaking?** → **Tradeoffs**.

### 1A — Tracing tree

**Problem.** `EventBus` is flat (`events.py:104`). Every event keys off
`turn: int`, but nothing identifies *which agent's turn 3* if you have
nested agents. v0.1.4 has no nested agents — but as soon as Theme 1
lands, the bus emits interleaved `TurnStarted(turn=1)` from three
different agents and the consumer can't tell them apart. The fix is
OTel-shaped span IDs.

**Proposed API.**
```python
# llmstitch/tracing.py
@dataclass(frozen=True, slots=True)
class Span:
    id: str
    parent_id: str | None
    kind: Literal["workflow", "agent", "turn", "llm_call", "tool_call"]
    name: str
    attributes: dict[str, Any]
    start_ns: int
    end_ns: int | None = None

class Tracer(Protocol):
    def start_span(self, kind, name, *, parent_id=None, attributes=None) -> Span: ...
    def end_span(self, span_id, *, attributes=None, status=None) -> None: ...

class NoopTracer: ...  # default

# llmstitch[otel]
from llmstitch.tracing.otel import OTelTracer
agent = Agent(provider=..., model=..., tracer=OTelTracer())
```
Every existing event gains optional `span_id: str | None = None` and
`parent_span_id: str | None = None`. `EventBus` and `Tracer` coexist:
bus is for cheap in-process observers, tracer is for export.

**Files.** new `tracing.py`, `tracing/otel.py`; light edits in
`agent.py:265-310` (`_apply_response`, `_run_tools`) to start/end spans;
field additions in `events.py`.

**Breaking?** Adding optional fields to frozen dataclasses is technically
additive *if you construct by keyword* — `AgentStarted(prompt, model)`
positional still works. Cleanest path is to call this v0.2-breaking and
document keyword-only construction.

**Tradeoffs.** Two systems (bus + tracer) is more surface than one. Reason
to keep both: different write patterns (high-volume in-process tap vs.
exportable parent-chain) and different consumers (a UI tailing logs vs.
Datadog/Honeycomb).

---

### 1B — Pluggable persistence

**Problem.** No pause/resume. Process restart mid-loop loses `messages` +
`usage`. Multi-agent platforms need this for HIL pauses (Theme 12),
cross-host retries, and audit. Today state is held in the `Agent`
instance only.

**Proposed API.**
```python
# llmstitch/storage.py
@dataclass
class RunState:
    run_id: str
    workflow_id: str | None
    messages: list[Message]
    usage: UsageTally
    span_id: str | None
    cursor: dict[str, Any]

class Storage(Protocol):
    async def save_run(self, state: RunState) -> None: ...
    async def load_run(self, run_id: str) -> RunState: ...
    async def save_checkpoint(self, run_id, name, state) -> None: ...
    async def load_checkpoint(self, run_id, name) -> RunState: ...

class InMemoryStorage(Storage): ...
class SQLiteStorage(Storage): ...   # stdlib only; ships in core
```
`Agent` gains `storage: Storage | None`, `run_id: str | None`. When
`storage` is set, `_apply_response` checkpoints after each turn.
`Agent.resume(run_id, storage)` re-enters the loop at the next turn.
**No pickle** — explicit JSON serialization. Frozen dataclasses make
this clean.

**Files.** new `storage/{__init__,memory,sqlite}.py`; new `Agent.resume`;
edits to `_apply_response` (`agent.py:265`).

**Breaking?** No.

**Tradeoffs.** SQLite in core is ~50 LOC, zero deps, and gives tenants a
real durable store for free. Postgres/Redis need vendor SDKs — better
as third-party packages or `[postgres]` / `[redis]` extras. Keep core
to memory + SQLite.

---

### 1C — Declarative definitions

**Problem.** A platform UI (React Flow, Notion-style) needs to *describe*
a Skill/Workflow as data: sent over the wire, edited, versioned. Today
`Skill` is a Python class (`tools.py:302`); there's no schema, no
`from_dict`, no way to validate user-submitted definitions before
instantiation.

**Proposed API.**
```python
skill_dict = {
    "name": "researcher",
    "version": 1,
    "description": "...",
    "system_prompt": "You are...",
    "tools": [{"ref": "tools.search"}, {"ref": "tools.read_file"}],
}
skill = Skill.from_dict(skill_dict, tool_resolver=registry.get)
skill.to_dict() == skill_dict   # round-trip

# With llmstitch[declarative]
from llmstitch.declarative import SkillSchema
SkillSchema.model_json_schema()   # → JSON Schema for UI validation
```
Tools become `ToolRef`s, not inline functions. `tool_resolver` is the
only callable input — everything else is data.

**Files.** new `declarative.py` (plain dict path, no pydantic) and
`declarative/pydantic.py` (gated import). Add `Skill.from_dict`/`to_dict`.

**Breaking?** No.

**Tradeoffs.** Two code paths (with/without pydantic) is mild duplication.
Worth it: the "zero-dep core" claim in `pyproject.toml:28` is the
differentiator vs. heavier frameworks. Pydantic is bigger than people
remember and pulls in compiled wheels.

---

### 1D — Multi-tenant audit

**Problem.** Mostly clean already (`Agent` is fully parameterized —
`agent.py:42`, no module-level state). Two real issues:

1. Adapters construct their own client in `__init__`. A platform that
   wants its own pre-configured `AsyncAnthropic` (custom transport,
   timeout, observability hooks) has to monkeypatch `self.client`.
2. Concurrency model isn't documented. `UsageTally.add` (`types.py:174`)
   is not thread-safe; two coroutines driving one `Agent` will race the
   tally.

**Proposed change.**
```python
adapter = AnthropicAdapter(client=my_preconfigured_AsyncAnthropic)   # new path
adapter = AnthropicAdapter(api_key="...", base_url="...")            # current path
```
Plus an `ARCHITECTURE.md` section: *"one `Agent` per logical run; share
`ToolRegistry` across agents only if every tool has
`is_concurrency_safe=True`; `UsageTally` is single-coroutine."*

**Files.** edits to all five adapters' `__init__`; doc section.

**Breaking?** No (additive kwarg).

**Tradeoffs.** None — unambiguously good.

---

### 1E — Budget aggregation

**Problem.** `cost_ceiling: float` (`agent.py:57`) is per-Agent. A
workflow with three nested agents at $5 ceiling each can't enforce
"total ≤ $10." There's also no `estimate()` for pre-flight cost checks.

**Proposed API.**
```python
budget = Budget(usd=10.00)
parent = Agent(..., budget=budget)
child  = Agent(..., budget=budget)   # same object, shared spend

# Mid-run, either agent's _apply_response calls budget.charge(cost) atomically;
# crossing the threshold raises BudgetExceeded.

est = await agent.estimate(prompt)
# EstimatedCost(input_tokens, max_output_tokens, low_usd, high_usd)
```
`cost_ceiling: float | None` becomes `budget: Budget | None`. Old kwarg
keeps working for one release with `DeprecationWarning`. `estimate()`
uses the existing `count_tokens` + `pricing` — works on Anthropic and
Gemini today.

**Files.** new `budget.py`; edits to `Agent.__init__` and
`_check_cost_ceiling` (`agent.py:312`); new `Agent.estimate`.

**Breaking?** Mild — kwarg rename with a deprecation cycle.

**Tradeoffs.** `Budget` is mutable (it tracks spend), which is the whole
point of sharing it. Document "not cross-process safe; use a
`Storage`-backed budget for that."

---

### 1F — Multi-agent primitives (the big one)

**Problem.** `Agent.run` is single-agent (`agent.py:59`). No handoff, no
parallel fan-out, no conditional, no map-reduce. Every multi-agent
platform reinvents this layer on top.

Two-layer design:

#### Lower layer — `agent_as_tool`

The cleanest delegation primitive. Any `Agent` becomes a `Tool` callable
by another agent.

```python
researcher = Agent(provider=..., model=..., system="...",
                   tools=[search, read_file])

writer = Agent(
    provider=..., model=..., system="...",
    tools=[agent_as_tool(researcher,
                         name="research",
                         description="Research a topic, returns notes")],
)
await writer.run("Write an essay on transformer architectures")
# writer's model decides when to call research();
# researcher runs to completion;
# writer sees the result as a normal tool result.
```
~30 LOC on top of `ToolRegistry`. Covers the 80% case: research-and-write,
supervisor/worker, most chained tasks.

#### Upper layer — `Workflow`

Declarative graph for orchestration that doesn't fit delegation
(parallel fan-out, conditional routing, HIL).

```python
wf = Workflow(
    nodes={
        "classify": AgentNode(agent=classifier),
        "route":    ConditionalNode(predicate=lambda s: s["category"]),
        "billing":  AgentNode(agent=billing_agent),
        "support":  AgentNode(agent=support_agent),
        "review":   HumanNode(prompt="Approve?"),
    },
    edges=[
        ("classify", "route"),
        ("route", {"billing": "billing", "support": "support"}),
        ("billing", "review"),
        ("support", "review"),
    ],
)
result = await wf.run(initial_state={"message": "..."}, budget=Budget(usd=5))
```
Five node types: `AgentNode`, `ParallelNode`, `ConditionalNode`,
`HumanNode` (pauses via 1B), `MapReduceNode`. Each node is a span under
the workflow root, so 1A's tracing tree falls out naturally.

Streaming: a workflow yields a single ordered `AsyncIterator[StreamEvent]`
from all child agents, with `span_id` distinguishing source. New events:
`HandoffStart`, `HandoffEnd`, `NodeStart`, `NodeEnd`.

**Files.** new `workflow.py`, `nodes.py`; `agent_as_tool` in `tools.py`;
new events in `events.py`.

**Breaking?** No — additive.

**Tradeoffs.** Scope creep is the main risk. Cap node types at five for
v0.2.0. Resist `LoopNode`, `SwitchNode`, etc. — most compose from
`ConditionalNode` + recursion via `agent_as_tool`. Add only when a real
platform user can't express something.

---

## Phase 2 sketches (v0.3.x)

- **HIL (Theme 12).** `await_human(span_id, prompt) -> response` pauses
  the agent and persists via 1B; expose webhook/queue resolution. Hard
  part is the resumption protocol; data model is small.
- **ToolExecutor (Theme 8).** Plug-in interface: `InProcess` (today's
  `asyncio.to_thread` path, `tools.py:152`), `Subprocess`, `Docker`,
  `HTTPRemote`. Per-tool timeout/memory/network limits. Lets platforms
  sandbox without forking.
- **Structured outputs (Theme 9).** `agent.run(prompt,
  response_model=Pydantic)` with parse-and-retry on validation failure.
  Composable with tool calls.

## Phase 3 sketches (v0.4.x)

- **Caching (Theme 10).** `prompt_cache: bool` flag wires Anthropic
  `cache_control` automatically; tool-result cache uses a user-supplied
  key-derivation hook.
- **Eval harness (Theme 11).** `Suite([Case(input, asserts), ...]).run(skill)`.
  Scorers: exact / regex / LLM-judge / custom. CI-friendly diff between
  skill versions.
- **Capability flags (Theme 13).** `AdapterCls.capabilities() -> {tools,
  vision, prompt_cache, structured_outputs, parallel_tools}`.
  `UnsupportedFeatureError` on mismatch.
- **Security middleware (Theme 14).** `pre_request_hooks` and
  `post_response_hooks` lists on `Agent`. Library ships hook
  *interfaces*, no policies.

---

## Decisions taken

1. **Backwards compatibility.** Break in v0.2.0; cut a `0.1.x` maintenance
   branch for bugfixes only.
2. **Sync vs async.** Async-first stays. Keep `run_sync` as a script
   convenience; do not widen the sync surface.
3. **Pydantic.** `[declarative]` extra, not core. Preserve the zero-dep
   core promise (`pyproject.toml:28`). Schemas degrade to plain
   `to_dict`/`from_dict` when pydantic is absent.
4. **OTel.** First-class `llmstitch.tracing.otel` behind `[otel]` extra.
   Generic `Tracer` protocol stays neutral.
5. **Eval harness.** Same package, `[eval]` extra. Split later only if it
   grows large.
6. **YAML.** Leave to the platform layer.

## Recommended ship order

**1A → 1D → 1B → 1E → 1C → 1F.**

- 1A first: small, standalone surface that 1B and 1F depend on.
- 1D second: nearly free, unblocks platform integration.
- 1B and 1E next: independent of multi-agent.
- 1C right before 1F so workflows can be declarative from day one.

Suggest landing 1A as a standalone `0.1.5` release before opening v0.2.0
for the rest, so the tracing-shape can bake without cascading rewrites
across adapters.
