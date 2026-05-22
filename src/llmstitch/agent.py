"""Agent run loop."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Any

from .errors import CostCeilingExceeded, MaxIterationsExceeded
from .events import (
    AgentStarted,
    AgentStopped,
    Event,
    EventBus,
    ModelRequestSent,
    ModelResponseReceived,
    RetryAttemptEvent,
    StopReason,
    ToolExecutionCompleted,
    ToolExecutionStarted,
    TurnStarted,
    UsageUpdated,
)
from .providers.base import ProviderAdapter
from .result import AgentResult, AgentResultEvent
from .retry import RetryAttempt, RetryPolicy, retry_call
from .tools import ToolRegistry
from .types import (
    CompletionResponse,
    Cost,
    Message,
    Pricing,
    StreamDone,
    StreamEvent,
    TextBlock,
    TokenCount,
    ToolResultBlock,
    ToolUseBlock,
    UsageTally,
)


@dataclass
class Agent:
    provider: ProviderAdapter
    model: str
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    system: str | None = None
    max_iterations: int = 10
    tool_timeout: float | None = 30.0
    max_tokens: int = 4096
    retry_policy: RetryPolicy | None = None
    pricing: Pricing = field(
        default_factory=lambda: Pricing(input_per_mtok=1.00, output_per_mtok=2.00)
    )
    usage: UsageTally = field(default_factory=UsageTally)
    event_bus: EventBus | None = None
    cost_ceiling: float | None = None
    wall_clock_timeout: float | None = None
    _run_id: str = field(default="", init=False, repr=False, compare=False)

    async def run(self, prompt: str | list[Message], *, run_id: str | None = None) -> list[Message]:
        """Drive the model → tool → model loop until the model stops calling tools.

        Returns the full message history (including the final assistant message).
        Raises `MaxIterationsExceeded` if the loop overruns, `CostCeilingExceeded`
        if a configured ceiling is crossed, `TimeoutError` if `wall_clock_timeout`
        elapses, or re-raises `CancelledError` if the run is cancelled. Pass
        `run_id` to tag every emitted event (else one is generated).
        """
        self._run_id = run_id or uuid.uuid4().hex
        messages = self._normalize_prompt(prompt)
        self._emit(AgentStarted(prompt=prompt, model=self.model))
        try:
            await self._run_under_timeout(messages)
        except asyncio.TimeoutError:
            self._emit(AgentStopped(stop_reason="timeout", turns=self.usage.turns))
            raise
        except asyncio.CancelledError:
            self._emit(AgentStopped(stop_reason="cancelled", turns=self.usage.turns))
            raise
        return messages

    async def _run_under_timeout(self, messages: list[Message]) -> None:
        """Run `_run_loop`, bounded by `wall_clock_timeout` when configured."""
        if self.wall_clock_timeout is None:
            await self._run_loop(messages)
        else:
            await asyncio.wait_for(self._run_loop(messages), self.wall_clock_timeout)

    async def _run_loop(self, messages: list[Message]) -> None:
        """Shared non-streaming loop body. Mutates `messages` in place.

        Emits terminal `AgentStopped` events only for outcomes it can name
        unambiguously (`complete`, `max_iterations`, `cost_ceiling`, `error`).
        `CancelledError` / `TimeoutError` are re-raised bare — the calling
        entry point owns the `cancelled` / `timeout` terminal events, since
        only it can tell a wall-clock cancel from an external one.
        """

        async def _complete() -> CompletionResponse:
            self.usage.record_call()
            return await self.provider.complete(**self._provider_kwargs(messages))

        try:
            for turn in range(1, self.max_iterations + 1):
                self._emit(TurnStarted(turn=turn))
                self._emit(ModelRequestSent(turn=turn, messages=list(messages)))
                response = await retry_call(self._instrumented_policy(turn), _complete)
                self._emit(ModelResponseReceived(turn=turn, response=response))
                if not await self._apply_response(response, messages, turn=turn):
                    self._emit(AgentStopped(stop_reason="complete", turns=self.usage.turns))
                    return
        except (asyncio.CancelledError, asyncio.TimeoutError):
            raise  # boundary owns the cancelled/timeout terminal event
        except BaseException as exc:
            self._emit_stopped_for(exc)
            raise

        self._emit(AgentStopped(stop_reason="max_iterations", turns=self.usage.turns))
        raise MaxIterationsExceeded(
            f"Agent exceeded max_iterations={self.max_iterations} without terminating"
        )

    async def run_stream(
        self, prompt: str | list[Message], *, run_id: str | None = None
    ) -> AsyncIterator[StreamEvent]:
        """Drive the model → tool → model loop, yielding events per model turn.

        Tool execution happens silently between turns (tool results are computed
        locally, not streamed). Each model turn emits one `StreamDone` event
        carrying that turn's assembled `CompletionResponse`; the stream ends
        when the model produces a turn with no tool calls. `wall_clock_timeout`
        does not apply to streaming.
        """
        self._run_id = run_id or uuid.uuid4().hex
        messages = self._normalize_prompt(prompt)
        self._emit(AgentStarted(prompt=prompt, model=self.model))

        try:
            for turn in range(1, self.max_iterations + 1):
                final_response: CompletionResponse | None = None
                self.usage.record_call()
                self._emit(TurnStarted(turn=turn))
                self._emit(ModelRequestSent(turn=turn, messages=list(messages)))
                async for event in self.provider.stream(**self._provider_kwargs(messages)):
                    if isinstance(event, StreamDone):
                        final_response = event.response
                    yield event

                if final_response is None:
                    raise RuntimeError(
                        f"{type(self.provider).__name__}.stream() ended without a StreamDone event"
                    )
                self._emit(ModelResponseReceived(turn=turn, response=final_response))

                if not await self._apply_response(final_response, messages, turn=turn):
                    self._emit(AgentStopped(stop_reason="complete", turns=self.usage.turns))
                    return
        except asyncio.CancelledError:
            self._emit(AgentStopped(stop_reason="cancelled", turns=self.usage.turns))
            raise
        except BaseException as exc:
            self._emit_stopped_for(exc)
            raise

        self._emit(AgentStopped(stop_reason="max_iterations", turns=self.usage.turns))
        raise MaxIterationsExceeded(
            f"Agent exceeded max_iterations={self.max_iterations} without terminating"
        )

    def run_sync(self, prompt: str | list[Message]) -> list[Message]:
        """Synchronous wrapper around `run()` for scripts and REPL use."""
        return asyncio.run(self.run(prompt))

    async def run_with_result(
        self, prompt: str | list[Message], *, run_id: str | None = None
    ) -> AgentResult:
        """Non-raising variant of `run()` that packages outcomes into `AgentResult`.

        Catches `MaxIterationsExceeded`, `CostCeilingExceeded`, a wall-clock
        `TimeoutError`, and any other exception raised by the provider or tool
        execution; never propagates them. `CancelledError` is the exception:
        cancellation is always re-raised (never swallowed into a result), after
        emitting a terminal `cancelled` event.
        """
        self._run_id = run_id or uuid.uuid4().hex
        messages = self._normalize_prompt(prompt)
        self._emit(AgentStarted(prompt=prompt, model=self.model))
        stop_reason: StopReason = "complete"
        error: Exception | None = None
        try:
            await self._run_under_timeout(messages)
        except MaxIterationsExceeded:
            stop_reason = "max_iterations"
        except CostCeilingExceeded as exc:
            stop_reason = "cost_ceiling"
            error = exc
        except asyncio.TimeoutError:
            stop_reason = "timeout"
            self._emit(AgentStopped(stop_reason="timeout", turns=self.usage.turns))
        except asyncio.CancelledError:
            self._emit(AgentStopped(stop_reason="cancelled", turns=self.usage.turns))
            raise
        except Exception as exc:  # noqa: BLE001 — caller opted into non-raising
            stop_reason = "error"
            error = exc
        return self._build_result(messages, stop_reason=stop_reason, error=error)

    async def run_stream_with_result(
        self, prompt: str | list[Message], *, run_id: str | None = None
    ) -> AsyncIterator[StreamEvent | AgentResultEvent]:
        """Non-raising streaming variant. Yields `StreamEvent`s, then `AgentResultEvent`.

        Tool results and message history are reconstructed from what the caller
        observes — same mechanism `run_stream` uses internally. Caller should
        iterate until the terminal `AgentResultEvent`. `CancelledError` is
        re-raised (after a `cancelled` event), never folded into a result.
        """
        self._run_id = run_id or uuid.uuid4().hex
        messages: list[Message] = self._normalize_prompt(prompt)
        stop_reason: StopReason = "complete"
        error: Exception | None = None
        self._emit(AgentStarted(prompt=prompt, model=self.model))

        try:
            for turn in range(1, self.max_iterations + 1):
                final_response: CompletionResponse | None = None
                self.usage.record_call()
                self._emit(TurnStarted(turn=turn))
                self._emit(ModelRequestSent(turn=turn, messages=list(messages)))
                async for event in self.provider.stream(**self._provider_kwargs(messages)):
                    if isinstance(event, StreamDone):
                        final_response = event.response
                    yield event

                if final_response is None:
                    raise RuntimeError(
                        f"{type(self.provider).__name__}.stream() ended without a StreamDone event"
                    )
                self._emit(ModelResponseReceived(turn=turn, response=final_response))

                if not await self._apply_response(final_response, messages, turn=turn):
                    break
            else:
                stop_reason = "max_iterations"
        except MaxIterationsExceeded:
            stop_reason = "max_iterations"
        except CostCeilingExceeded as exc:
            stop_reason = "cost_ceiling"
            error = exc
        except asyncio.CancelledError:
            self._emit(AgentStopped(stop_reason="cancelled", turns=self.usage.turns))
            raise
        except Exception as exc:  # noqa: BLE001 — caller opted into non-raising
            stop_reason = "error"
            error = exc

        self._emit(AgentStopped(stop_reason=stop_reason, turns=self.usage.turns, error=error))
        yield AgentResultEvent(
            result=self._build_result(messages, stop_reason=stop_reason, error=error)
        )

    def with_provider(
        self,
        provider: ProviderAdapter,
        *,
        tools: ToolRegistry | None = None,
        event_bus: EventBus | None = None,
    ) -> Agent:
        """Return a clone bound to `provider`, with a zeroed `UsageTally`.

        The BYOK idiom: build a fresh adapter holding the per-run key and clone
        the agent for that run, so a decrypted key never outlives the request.
        `tools` and `event_bus` are copied by reference unless overridden — pass
        `tools=` when each run needs its own registry (e.g. per-tenant tools
        bound via `Tool.with_bound`). A shared bus is safe across runs because
        every event carries the run's `run_id`.
        """
        clone = replace(self, provider=provider, usage=UsageTally())
        if tools is not None:
            clone.tools = tools
        if event_bus is not None:
            clone.event_bus = event_bus
        return clone

    def fresh(self) -> Agent:
        """Return a clone with a zeroed `UsageTally`, same provider and config.

        The explicit single-line idiom for per-request accounting when reusing
        one configured agent: `agent.fresh().run_with_result(prompt)`.
        """
        return replace(self, usage=UsageTally())

    async def count_tokens(self, prompt: str | list[Message]) -> TokenCount:
        """Count input tokens for `prompt` as if `run(prompt)` were about to be called.

        Forwards to `provider.count_tokens`; raises `NotImplementedError` if
        the adapter has no native token-counting endpoint (true for OpenAI,
        Groq, and OpenRouter in v0.1.3).
        """
        messages = self._normalize_prompt(prompt)
        return await self.provider.count_tokens(
            model=self.model,
            messages=messages,
            system=self.system,
            tools=self.tools.definitions() or None,
        )

    def cost(self) -> Cost:
        """Compute the USD cost of everything tallied in `self.usage` so far.

        Prices against `self.pricing`. The default is a placeholder
        (`Pricing(input_per_mtok=1.00, output_per_mtok=2.00)`) — pass a
        real `pricing=Pricing(...)` to the agent when you want costs that
        reflect actual vendor rates. Call `self.usage.cost(some_pricing)`
        directly to price the same tally against multiple rate cards.
        """
        return self.usage.cost(self.pricing)

    # --- private helpers ---

    @staticmethod
    def _normalize_prompt(prompt: str | list[Message]) -> list[Message]:
        """Coerce a `str` prompt into `[user message]`; copy a list as-is."""
        if isinstance(prompt, str):
            return [Message(role="user", content=prompt)]
        return list(prompt)

    def _provider_kwargs(self, messages: list[Message]) -> dict[str, Any]:
        """Shared kwargs passed to `provider.complete(...)` and `provider.stream(...)`."""
        return {
            "model": self.model,
            "messages": messages,
            "system": self.system,
            "tools": self.tools.definitions() or None,
            "max_tokens": self.max_tokens,
        }

    async def _apply_response(
        self,
        response: CompletionResponse,
        messages: list[Message],
        *,
        turn: int,
    ) -> bool:
        """Fold one model turn into the conversation.

        Updates `usage`, appends the assistant message, enforces the cost
        ceiling, runs any tool calls, and appends tool results. Returns
        `True` if the loop should continue (the model called tools) or
        `False` if it should stop (the model produced a final response).
        """
        self.usage.add(response.usage)
        self._emit(UsageUpdated(turn=turn, usage=self.usage.snapshot(), delta=response.usage))
        self._check_cost_ceiling()
        messages.append(Message(role="assistant", content=list(response.content)))
        tool_uses = response.tool_uses()
        if not tool_uses:
            return False
        results = await self._run_tools(tool_uses, turn=turn)
        messages.append(Message(role="user", content=list(results)))
        return True

    async def _run_tools(
        self, tool_uses: list[ToolUseBlock], *, turn: int
    ) -> list[ToolResultBlock]:
        """Execute `tool_uses` through the registry, emitting per-tool events."""
        if self.event_bus is None:
            return await self.tools.run(tool_uses, timeout=self.tool_timeout)

        def _on_start(call: ToolUseBlock) -> None:
            self._emit(ToolExecutionStarted(turn=turn, call=call))

        def _on_complete(call: ToolUseBlock, result: ToolResultBlock, duration_s: float) -> None:
            self._emit(
                ToolExecutionCompleted(turn=turn, call=call, result=result, duration_s=duration_s)
            )

        return await self.tools.run(
            tool_uses,
            timeout=self.tool_timeout,
            on_start=_on_start,
            on_complete=_on_complete,
        )

    def _check_cost_ceiling(self) -> None:
        """Raise `CostCeilingExceeded` if running cost has crossed `self.cost_ceiling`."""
        if self.cost_ceiling is None:
            return
        spent = self.cost().total
        if spent > self.cost_ceiling:
            raise CostCeilingExceeded(spent=spent, ceiling=self.cost_ceiling)

    def _emit(self, event: Event) -> None:
        """Dispatch an event to the configured bus (no-op when none).

        Stamps the current `run_id` at this single chokepoint so call sites
        never have to thread it through.
        """
        if self.event_bus is not None:
            self.event_bus.emit(replace(event, run_id=self._run_id))

    def _emit_stopped_for(self, exc: BaseException) -> None:
        """Emit the correct terminal `AgentStopped` for an exception about to propagate.

        Only called for exceptions `_run_loop` / the streaming loops own —
        cancellation and wall-clock timeout are handled at the entry-point
        boundary, not here.
        """
        if isinstance(exc, MaxIterationsExceeded):
            self._emit(AgentStopped(stop_reason="max_iterations", turns=self.usage.turns))
        elif isinstance(exc, CostCeilingExceeded):
            self._emit(AgentStopped(stop_reason="cost_ceiling", turns=self.usage.turns, error=exc))
        elif isinstance(exc, Exception):
            self._emit(AgentStopped(stop_reason="error", turns=self.usage.turns, error=exc))

    def _build_result(
        self,
        messages: list[Message],
        *,
        stop_reason: StopReason,
        error: Exception | None,
    ) -> AgentResult:
        """Assemble an `AgentResult` from current agent state and the final history."""
        text = ""
        for msg in reversed(messages):
            if msg.role == "assistant":
                if isinstance(msg.content, str):
                    text = msg.content
                else:
                    text = "".join(b.text for b in msg.content if isinstance(b, TextBlock))
                break
        return AgentResult(
            messages=messages,
            text=text,
            stop_reason=stop_reason,
            turns=self.usage.turns,
            usage=self.usage.snapshot(),
            cost=self.cost(),
            error=error,
            run_id=self._run_id,
        )

    def _instrumented_policy(self, turn: int) -> RetryPolicy | None:
        """Return `retry_policy` with `on_retry` wrapped for this turn.

        The wrapper ticks `usage.retries` and emits a `RetryAttemptEvent`
        (closing over `turn`) before forwarding to the user's own `on_retry`
        callback. Returns `None` when no policy is configured — `retry_call`
        then short-circuits with zero overhead.
        """
        policy = self.retry_policy
        if policy is None:
            return None
        user_cb = policy.on_retry

        def _count_and_forward(attempt: RetryAttempt) -> None:
            self.usage.record_retry()
            self._emit(
                RetryAttemptEvent(
                    turn=turn,
                    attempt=attempt.attempt,
                    delay=attempt.delay,
                    exc_type=type(attempt.exc).__name__,
                    exc_message=str(attempt.exc),
                )
            )
            if user_cb is not None:
                user_cb(attempt)

        return replace(policy, on_retry=_count_and_forward)


# Re-export for backwards compatibility; canonical home is `llmstitch.errors`.
__all__ = ["Agent", "MaxIterationsExceeded"]
