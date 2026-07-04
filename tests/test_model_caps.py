"""Tests for the provider-agnostic effort-to-thinking-params mapping."""

from __future__ import annotations

from llmstitch.model_caps import MODEL_CAPS, resolve_thinking_params


def test_resolve_thinking_params_unknown_model_returns_empty() -> None:
    assert resolve_thinking_params("not-a-real-model") == {}


def test_resolve_thinking_params_openai_style() -> None:
    params = resolve_thinking_params("o3", effort="low")
    assert params == {"reasoning_effort": "low"}


def test_resolve_thinking_params_defaults_to_model_default_effort() -> None:
    caps = MODEL_CAPS["deepseek-reasoner"]
    params = resolve_thinking_params("deepseek-reasoner")
    default_params = resolve_thinking_params("deepseek-reasoner", effort=caps.default_effort)
    assert params == default_params


def test_resolve_thinking_params_deepseek_collapses_tiers_and_sets_extra_body() -> None:
    low = resolve_thinking_params("deepseek-reasoner", effort="low")
    xhigh = resolve_thinking_params("deepseek-reasoner", effort="xhigh")
    assert low["reasoning_effort"] == "high"
    assert xhigh["reasoning_effort"] == "max"
    assert low["extra_body"] == {"thinking": {"type": "enabled"}}


def test_resolve_thinking_params_anthropic_style_budget_tokens() -> None:
    params = resolve_thinking_params("claude-opus-4-5", effort="high")
    assert params == {"thinking": {"type": "enabled", "budget_tokens": 16000}}


def test_resolve_thinking_params_unrecognized_effort_falls_back_to_high() -> None:
    params = resolve_thinking_params("o3", effort="not-a-real-effort")
    assert params == {"reasoning_effort": "high"}
