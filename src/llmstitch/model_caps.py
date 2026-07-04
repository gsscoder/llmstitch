"""Provider-agnostic mapping from an abstract reasoning "effort" to the
concrete extra params each vendor's API expects to enable extended thinking.

Callers pass a `model` name and an optional `effort` (`"low"`, `"medium"`,
`"high"`, `"xhigh"`, `"max"`) and get back a `dict` to splat as `extra_params`
into `Agent(...)` / `ProviderAdapter.complete(...)`. Unknown models or models
without thinking support return `{}` — always safe to call unconditionally.

The bundled `MODEL_CAPS` table is illustrative, not exhaustive: it covers a
few current reasoning models per vendor family so the mapping's shape is
clear. Extend it (or build your own `dict[str, ModelCaps]` and call
`resolve_thinking_params` logic directly) for models not listed here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCaps:
    thinking: bool = False
    thinking_style: str | None = None  # "openai" | "deepseek" | "anthropic"
    default_effort: str = "medium"


MODEL_CAPS: dict[str, ModelCaps] = {
    "deepseek-reasoner": ModelCaps(thinking=True, thinking_style="deepseek", default_effort="high"),
    "o3": ModelCaps(thinking=True, thinking_style="openai"),
    "o4-mini": ModelCaps(thinking=True, thinking_style="openai"),
    "o3-mini": ModelCaps(thinking=True, thinking_style="openai"),
    "claude-opus-4-5": ModelCaps(thinking=True, thinking_style="anthropic"),
    "claude-sonnet-4-5": ModelCaps(thinking=True, thinking_style="anthropic"),
}

_EFFORT_TO_PARAMS: dict[str, dict[str, dict]] = {
    "openai": {
        "low": {"reasoning_effort": "low"},
        "medium": {"reasoning_effort": "medium"},
        "high": {"reasoning_effort": "high"},
        "xhigh": {"reasoning_effort": "high"},
        "max": {"reasoning_effort": "high"},
    },
    "deepseek": {
        # DeepSeek's API only recognizes two real reasoning tiers; the five-way
        # effort scale collapses onto them rather than pretending finer control.
        "low": {"reasoning_effort": "high"},
        "medium": {"reasoning_effort": "high"},
        "high": {"reasoning_effort": "high"},
        "xhigh": {"reasoning_effort": "max"},
        "max": {"reasoning_effort": "max"},
    },
    "anthropic": {
        "low": {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        "medium": {"thinking": {"type": "enabled", "budget_tokens": 8000}},
        "high": {"thinking": {"type": "enabled", "budget_tokens": 16000}},
        "xhigh": {"thinking": {"type": "enabled", "budget_tokens": 32000}},
        "max": {"thinking": {"type": "enabled", "budget_tokens": 32768}},
    },
}


def resolve_thinking_params(model: str, effort: str | None = None) -> dict:
    """Return extra_params to enable thinking for the given model and effort.

    Returns `{}` if the model is not in `MODEL_CAPS` or does not support
    thinking — safe to call unconditionally for any model name.
    """
    caps = MODEL_CAPS.get(model)
    if caps is None or not caps.thinking or caps.thinking_style is None:
        return {}
    effective_effort = effort or caps.default_effort
    style_map = _EFFORT_TO_PARAMS.get(caps.thinking_style, {})
    params = dict(style_map.get(effective_effort, style_map.get("high", {})))
    if caps.thinking_style == "deepseek":
        params["extra_body"] = {"thinking": {"type": "enabled"}}
    return params


__all__ = ["ModelCaps", "MODEL_CAPS", "resolve_thinking_params"]
