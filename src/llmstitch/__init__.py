"""llmstitch — a provider-agnostic LLM toolkit."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .agent import Agent
from .errors import CostCeilingExceeded, MaxIterationsExceeded
from .events import (
    AgentStarted,
    AgentStopped,
    Event,
    EventBus,
    ModelRequestSent,
    ModelResponseReceived,
    RetryAttemptEvent,
    ThinkingChunkReceived,
    ToolExecutionCompleted,
    ToolExecutionStarted,
    TurnStarted,
    UsageUpdated,
)
from .model_caps import ModelCaps, MODEL_CAPS, resolve_thinking_params
from .result import AgentResult, AgentResultEvent
from .retry import RetryAttempt, RetryPolicy
from .tools import Skill, Tool, ToolRegistry, tool
from .types import (
    CompletionResponse,
    ContentBlock,
    Cost,
    Message,
    MessageStop,
    Pricing,
    Role,
    StreamDone,
    StreamEvent,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    TokenCount,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
    ToolUseDelta,
    ToolUseStart,
    ToolUseStop,
    UsageTally,
)

try:
    __version__ = version("llmstitch")
except PackageNotFoundError:  # pragma: no cover — only hit in unusual dev layouts
    __version__ = "0.0.0+local"

__all__ = [
    "Agent",
    "MaxIterationsExceeded",
    "CostCeilingExceeded",
    "tool",
    "Tool",
    "Skill",
    "ToolRegistry",
    "Message",
    "Role",
    "TextBlock",
    "ThinkingBlock",
    "ToolUseBlock",
    "ToolResultBlock",
    "ContentBlock",
    "ToolDefinition",
    "CompletionResponse",
    "TextDelta",
    "ThinkingDelta",
    "ToolUseStart",
    "ToolUseDelta",
    "ToolUseStop",
    "MessageStop",
    "StreamDone",
    "StreamEvent",
    "TokenCount",
    "UsageTally",
    "Pricing",
    "Cost",
    "RetryPolicy",
    "RetryAttempt",
    "EventBus",
    "Event",
    "AgentStarted",
    "TurnStarted",
    "ModelRequestSent",
    "ModelResponseReceived",
    "RetryAttemptEvent",
    "ToolExecutionStarted",
    "ToolExecutionCompleted",
    "UsageUpdated",
    "AgentStopped",
    "AgentResult",
    "AgentResultEvent",
    "ModelCaps",
    "MODEL_CAPS",
    "resolve_thinking_params",
    "__version__",
]
