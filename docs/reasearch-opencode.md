# Research: lessons from opencode-ai/opencode

Source: https://github.com/opencode-ai/opencode (archived; succeeded by
Charm's *Crush*). Read at commit on `main`, April 2026.

opencode is a Go-based terminal AI coding agent — different domain from
llmstitch (application vs. library), but the architecture surfaces
several primitives we are either missing or about to build. This doc
captures what is worth folding into the v0.2 plan in
`docs/reasearch.md`.

## What opencode is

- Go CLI + Bubble Tea TUI.
- Multi-provider: Anthropic, OpenAI, Gemini, Bedrock, Groq, Azure,
  OpenRouter, Vertex, Copilot, xAI.
- SQLite-backed sessions / messages / files (sqlc-generated queries).
- MCP-aware (stdio + SSE).
- Permission system gating every destructive tool.
- Auto-compaction at 95% context window.
- LSP integration for code intelligence.

## Lessons that confirm our v0.2 plan

### 1. Agent-as-tool works in production

`internal/llm/agent/agent-tool.go:43-97` implements exactly what
Phase 1F proposes. Sub-agent gets a stateless run, parent waits on the
result channel, parent absorbs the cost
(`parentSession.Cost += updatedSession.Cost`, line 90). Validates the
design.

### 2. Sub-agents are the same Agent type with different config

No subclassing for "researcher" vs "summarizer" — just a different
system prompt and a different tool subset
(`internal/llm/agent/agent.go:706-758`,
`internal/llm/agent/tools.go:43-51`). Their `TaskAgentTools` is a
read-only subset — same idea as our `ToolRegistry.read_only_subset()`
(`tools.py:210`).

### 3. Cost rollup ↔ shared `Budget`

They walk parent/child sessions explicitly
(`agent-tool.go:90`); our 1E `Budget(usd=...)` object does the same
with less ceremony and is automatically shared across nested agents.

### 4. No pickle, tagged-union JSON for message parts

`partWrapper{Type, Data}` (`internal/message/message.go:175-211`) is
exactly what 1B's storage layer needs for serializing `ContentBlock`s.

### 5. SQLite is the right durable default

opencode went straight to SQLite via sqlc, no in-memory option in core.
Confirms 1B's choice.

## New items, not in our v0.2 plan, worth folding in

### 6. Permission service is a HIL primitive

`internal/permission/permission.go` is the cleanest design I have seen
for "tool needs human approval mid-run":

- Tool calls `permissions.Request(...)`.
- Broker publishes `PermissionRequest` to subscribers (UI / Slack /
  queue / webhook).
- The grant/deny path writes to a `chan bool` keyed by request ID;
  the tool unblocks on the channel response.
- Persistent grants per session (`GrantPersistant`).
- Auto-approve allowlists per session.

**This collapses Themes 12 (HIL) and 14 (security middleware) into one
cleaner abstraction.** Should drive Phase 1F's `HumanNode` engine, not
be a Phase 2 afterthought.

### 7. Cancellation is first-class

Every `Run` takes a `context.Context` with `WithCancel`; an
`activeRequests sync.Map` tracks per-session cancel funcs
(`agent.go:117-152`). llmstitch has no cancel handle — `Agent.run()`
is uninterruptible.

Python equivalent: pass an `asyncio.Event` (or a small
`CancellationToken`) and check it inside `_apply_response`. Should be
in v0.2.0; cheap and important for any hosted use.

### 8. Auto-compaction at 95% of context window

Built-in (not optional). When token usage crosses the threshold:

1. Summarize the conversation via the configured summarizer agent.
2. Start a new session linked via `parent_session_id`.
3. Transplant the summary as the new "user" message
   (`agent.go:255-267`, `agent.go:535-704`).

For long-running agents this is the difference between "works" and
"OOM after an hour". Add as
`CompactionPolicy(threshold=0.95, summarizer=Agent(...))` — slots
cleanly into 1B (needs persistence) and 1F (uses `agent_as_tool`).

### 9. Sessions are a tree, not a flat run

`Session.ParentSessionID` (`internal/session/session.go:14`) lets the
title generator, summarizer, and sub-agents all live as child
sessions. Title generation runs as a fire-and-forget background
sub-session.

Our 1B `RunState` should grow `parent_run_id` — small change, large
enabler.

### 10. Bounded-channel event broker (drop on full)

`internal/pubsub/broker.go:110-115`:

```go
for _, sub := range subscribers {
    select {
    case sub <- event:
    default:    // drop if subscriber buffer is full
    }
}
```

Slow subscribers do not block emission. Our `EventBus.emit` walks
`_subscribers` synchronously (`events.py:131-139`); a slow subscriber
stalls the agent loop. Add a `bounded=True, on_full="drop"` mode to
`bus.subscribe()`.

### 11. MCP is just a tool factory

`mcpTool` implements `BaseTool` like any other tool; an MCP server is
one config entry, not a special integration
(`internal/llm/agent/mcp-tools.go:131-167`). Tool discovery happens
once at startup via `ListTools`. Confirms the roadmap note that MCP
should be a tool adapter, not a parallel agent loop.

### 12. Per-provider prompt variants

`prompt.GetAgentPrompt(agentName, model.Provider)` picks prompt by
*both* role and provider, because different vendors respond to
different prompt styles (Claude likes XML tags; GPT prefers markdown).

Our `Skill.system_prompt` is one string. Small upgrade:
`system_prompt: str | dict[str, str]` keyed by provider name.

## What we have that opencode doesn't

- Async-native (Go routines vs Python asyncio is a wash; the typed
  primitives are not).
- Typed `StreamEvent` union (their stream events are Go strings on a
  union struct).
- Parallel tool concurrency safety flags
  (`is_concurrency_safe` / `is_read_only`).
- Retry/backoff abstraction (`RetryPolicy`).
- Non-raising `run_with_result`.
- `Pricing` as a separate primitive (they hardcode per-model rates in
  `internal/llm/models/models.go`).

## Revised v0.2 cut

Fold lessons 6, 7, 9, 10 into Phase 1 (none are large):

- **1A++** — `EventBus` gets `bounded=True` mode (lesson 10).
- **1B++** — `RunState.parent_run_id` (lesson 9).
- **1D++** — every `Agent.run*` accepts a `cancel: asyncio.Event | None`,
  checked inside `_apply_response` (lesson 7). New stop reason
  `cancelled`.
- **1F++** — `HumanNode` uses a permission-service-style API (lesson 6).
  One primitive serves both HIL and security middleware: a tool request,
  a published event, an async response. **Themes 12 + 14 collapse into
  this single primitive.**

Push to Phase 2:

- **CompactionPolicy** (lesson 8) — depends on 1B + 1F.
- **Per-provider prompt variants** (lesson 12) — pure DX upgrade, can
  ship any time.

## File index (for re-reading)

- `internal/llm/agent/agent.go` — main run loop, summarizer
- `internal/llm/agent/agent-tool.go` — agent-as-tool
- `internal/llm/agent/mcp-tools.go` — MCP integration
- `internal/llm/agent/tools.go` — coder vs task agent tool sets
- `internal/llm/provider/provider.go` — provider abstraction (functional
  options pattern)
- `internal/permission/permission.go` — HIL / security primitive
- `internal/pubsub/broker.go` — bounded event broker
- `internal/message/message.go` — tagged-union JSON for content parts
- `internal/session/session.go` — session tree (`ParentSessionID`)
- `internal/llm/prompt/summarizer.go` — summarizer prompt
