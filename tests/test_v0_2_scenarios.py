"""Use-case / integration scenarios for v0.2.0.

These mirror how llmstitch is actually deployed — a multi-tenant orchestrator
that runs many jobs through one process: BYOK per-run providers, tenant-scoped
tools, an audit pipeline on a shared EventBus, stale-job cancellation, and
nested agent-as-tool composition. They exercise the new mechanisms together
rather than in isolation.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any

import pytest

from llmstitch import (
    Agent,
    AgentStarted,
    AgentStopped,
    EventBus,
    ToolRegistry,
    UsageUpdated,
    tool,
)
from llmstitch.types import CompletionResponse, TextBlock, ToolUseBlock

from .conftest import FakeAdapter


def _text(text: str = "ok", *, inp: int = 1, out: int = 1) -> CompletionResponse:
    return CompletionResponse(
        content=[TextBlock(text=text)],
        stop_reason="end_turn",
        usage={"input_tokens": inp, "output_tokens": out},
    )


def _call_tool(name: str, **args: Any) -> CompletionResponse:
    return CompletionResponse(
        content=[ToolUseBlock(id="c1", name=name, input=args)],
        stop_reason="tool_use",
        usage={"input_tokens": 1, "output_tokens": 1},
    )


# ---------- Multi-tenant audit pipeline on a shared bus ---------- #


async def test_multi_tenant_shared_bus_demuxes_by_run_id() -> None:
    """Many customers' jobs run at the same time and all send events to one shared bus.
    Checks that each job's events can be told apart by their run id, and that one job's
    token counts never leak into another's."""
    bus = EventBus()
    events: list[Any] = []
    bus.subscribe(events.append)
    template = Agent(provider=FakeAdapter([]), model="m", event_bus=bus)

    async def run_tenant(tid: str) -> Any:
        agent = template.with_provider(FakeAdapter([_text(f"hi {tid}", inp=10, out=2)]))
        return await agent.run_with_result("hello", run_id=tid)

    tids = [f"t{i}" for i in range(5)]
    results = await asyncio.gather(*(run_tenant(t) for t in tids))

    assert {r.run_id for r in results} == set(tids)
    assert all(r.usage.total_tokens == 12 for r in results)  # usage isolated per run

    by_run: dict[str, list[Any]] = defaultdict(list)
    for e in events:
        by_run[e.run_id].append(e)
    assert set(by_run) == set(tids)
    for evs in by_run.values():
        assert any(isinstance(e, AgentStarted) for e in evs)
        assert any(isinstance(e, AgentStopped) and e.stop_reason == "complete" for e in evs)


async def test_concurrent_interleaved_runs_have_no_run_id_bleed() -> None:
    """Start several jobs, pause each one mid-call, then let them finish in a jumbled
    order. Checks that even when jobs overlap, every event still belongs to the right
    job (each job uses its own agent copy)."""
    bus = EventBus()
    events: list[Any] = []
    bus.subscribe(events.append)
    template = Agent(provider=FakeAdapter([]), model="m", event_bus=bus)
    tids = [f"t{i}" for i in range(4)]
    gates = {t: (asyncio.Event(), asyncio.Event()) for t in tids}  # (entered, block)

    async def run_tenant(t: str) -> Any:
        entered, block = gates[t]
        adapter = FakeAdapter([_text(t, inp=7, out=1)], block=block, entered=entered)
        return await template.with_provider(adapter).run_with_result("x", run_id=t)

    tasks = [asyncio.create_task(run_tenant(t)) for t in tids]
    for t in tids:  # wait until every run is parked inside the provider call
        await asyncio.wait_for(gates[t][0].wait(), timeout=1.0)
    for t in reversed(tids):  # release reversed to force interleaved resumption
        gates[t][1].set()
    await asyncio.gather(*tasks)

    by_run: dict[str, list[Any]] = defaultdict(list)
    for e in events:
        by_run[e.run_id].append(e)
    assert set(by_run) == set(tids)
    for t in tids:
        assert all(e.run_id == t for e in by_run[t])
        assert any(isinstance(e, AgentStopped) and e.stop_reason == "complete" for e in by_run[t])


async def test_audit_pipeline_captures_immutable_rows_per_run() -> None:
    """An audit listener saves each job's token counts and final status, keyed by run id.
    Checks that a later job never overwrites an earlier job's saved numbers."""
    bus = EventBus()
    rows: dict[str, dict[str, Any]] = {}

    def audit_writer(e: Any) -> None:
        if isinstance(e, UsageUpdated):
            rows.setdefault(e.run_id, {})["usage"] = e.usage  # snapshot, not alias
        elif isinstance(e, AgentStopped):
            rows.setdefault(e.run_id, {})["stop_reason"] = e.stop_reason

    bus.subscribe(audit_writer)
    template = Agent(provider=FakeAdapter([]), model="m", event_bus=bus)

    async def run(tid: str, inp: int) -> None:
        await template.with_provider(FakeAdapter([_text(tid, inp=inp, out=1)])).run_with_result(
            "x", run_id=tid
        )

    await run("j1", 10)
    await run("j2", 50)

    assert rows["j1"]["usage"].input_tokens == 10  # not overwritten by j2
    assert rows["j2"]["usage"].input_tokens == 50
    assert rows["j1"]["stop_reason"] == "complete"


# ---------- BYOK: per-run provider isolation ---------- #


async def test_byok_each_run_uses_its_own_provider() -> None:
    """Each request makes a copy of the agent that uses that request's own API key /
    provider. Checks each key is used exactly once, token counts stay separate per
    request, and the shared template agent itself never runs."""
    template = Agent(provider=FakeAdapter([]), model="m")
    a1 = FakeAdapter([_text("one", inp=3, out=1)])
    a2 = FakeAdapter([_text("two", inp=8, out=2)])

    r1 = await template.with_provider(a1).run_with_result("x", run_id="r1")
    r2 = await template.with_provider(a2).run_with_result("x", run_id="r2")

    assert len(a1.calls) == 1 and len(a2.calls) == 1  # each key used exactly once
    assert r1.usage.total_tokens == 4
    assert r2.usage.total_tokens == 10
    assert template.usage.total_tokens == 0  # the template itself never ran


# ---------- Tenant-scoped tools end-to-end ---------- #


async def test_tenant_scoped_tools_inject_correct_tenant() -> None:
    """Each customer's agent gets the same tool, but locked to that customer's id. The
    model calls the tool with no id; checks each run uses its own customer id, which the
    model can neither see nor fake."""
    seen: list[str] = []

    @tool(hidden_params={"tenant_id"})
    def whoami(tenant_id: str) -> str:
        seen.append(tenant_id)
        return tenant_id

    def build(tenant_id: str) -> Agent:
        registry = ToolRegistry()
        registry.register(whoami.with_bound(tenant_id=tenant_id))
        # The model calls whoami() with NO args — tenant_id is bound server-side.
        provider = FakeAdapter([_call_tool("whoami"), _text("done")])
        return Agent(provider=provider, model="m", tools=registry)

    await build("acct_A").run("who am i?", run_id="A")
    await build("acct_B").run("who am i?", run_id="B")

    assert seen == ["acct_A", "acct_B"]  # each agent ran with its own tenant scope


# ---------- Stale-job sweeper cancellation ---------- #


async def test_stale_job_cancellation_signals_run_ended() -> None:
    """A background cleaner cancels a job that's stuck waiting. Checks the audit listener
    still gets a final 'cancelled' event with the job's id, so "this job ended" is never
    missed."""
    entered, block = asyncio.Event(), asyncio.Event()
    bus = EventBus()
    stops: list[AgentStopped] = []
    bus.subscribe(lambda e: stops.append(e) if isinstance(e, AgentStopped) else None)
    agent = Agent(
        provider=FakeAdapter([_text("x")], block=block, entered=entered),
        model="m",
        event_bus=bus,
    )

    task = asyncio.create_task(agent.run("long job", run_id="stuck"))
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    task.cancel()  # the sweeper kills it
    with pytest.raises(asyncio.CancelledError):
        await task

    assert stops and stops[-1].stop_reason == "cancelled"
    assert stops[-1].run_id == "stuck"


# ---------- Nested agent-as-tool ---------- #


async def test_nested_agent_as_tool_distinct_run_ids_and_usage() -> None:
    """One agent uses a tool that runs a second, helper agent inside it. Checks the two
    runs keep separate ids and that adding the helper's token usage onto the outer
    agent's adds up correctly."""
    inner = Agent(provider=FakeAdapter([_text("inner answer", inp=10, out=2)]), model="inner-m")
    inner_run_ids: list[str] = []

    @tool
    async def delegate(question: str) -> str:
        """Delegate to the inner specialist agent."""
        result = await inner.run_with_result(question, run_id="inner-run")
        inner_run_ids.append(result.run_id)
        return result.text

    outer = Agent(
        provider=FakeAdapter(
            [_call_tool("delegate", question="q"), _text("outer answer", inp=3, out=1)]
        ),
        model="outer-m",
    )
    outer.tools.register(delegate)

    result = await outer.run_with_result("do it", run_id="outer-run")

    assert result.run_id == "outer-run"
    assert inner_run_ids == ["inner-run"]  # inner ran under its own id
    assert "outer answer" in result.text
    assert inner.usage.turns == 1

    # The documented usage-propagation pattern still adds up: the outer agent
    # ran two turns (the tool-call turn 1+1, then the answer 3+1 = 6 total) and
    # the inner agent ran one turn (10+2 = 12).
    assert outer.usage.total_tokens == 6
    assert inner.usage.total_tokens == 12
    assert outer.usage.total_tokens + inner.usage.total_tokens == 18
