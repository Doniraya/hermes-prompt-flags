"""Provider wire-shaping adapter for chat_completions, codex_responses, and anthropic_messages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .models import EFFORT_LEVELS, TurnOverride

_OPENAI_COMPAT_EFFORTS: tuple[str, ...] = EFFORT_LEVELS
_CHAT_NARROW_MODELS: tuple[tuple[tuple[str, ...], tuple[str, ...], dict[str, str] | None], ...] = (
    (("glm-5.2",), ("high", "max"), {"xhigh": "max"}),
    (("glm-5.3",), ("low", "medium", "high", "max"), None),
    (("kimi-k3",), ("low", "high", "max"), {"medium": "high", "xhigh": "max"}),
    (("kimi-k2",), ("low", "medium", "high"), None),
    (("grok-4.6", "grok-4.7", "grok-5"), ("low", "medium", "high", "xhigh"), None),
    (("grok-",), ("low", "medium", "high"), None),
)
_CODEX_GPT56_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh", "max")
_CODEX_LEGACY_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh")
_CODEX_NO_DISABLE_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")

_CODEX_NO_DISABLE_PREFIXES: tuple[str, ...] = ("gpt-6-astra", "gpt-6.2-astra", "gpt-6.1-sol")
_CODEX_MAX_PREFIXES: tuple[str, ...] = (
    "gpt-5.6",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-6-terra",
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6.2-",
)

_ANTHROPIC_THINKING_BUDGET: dict[str, int] = {
    "minimal": 4000,
    "low": 4000,
    "medium": 8000,
    "high": 16000,
    "xhigh": 32000,
    "max": 32000,
}
_ANTHROPIC_ADAPTIVE_MAP: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}
_LEGACY_MANUAL_CLAUDE_SUBSTRINGS: tuple[str, ...] = (
    "claude-3",
    "claude-opus-4-0",
    "claude-opus-4.0",
    "claude-opus-4-1",
    "claude-opus-4.1",
    "claude-sonnet-4-0",
    "claude-sonnet-4.0",
    "claude-opus-4-2025",
    "claude-sonnet-4-2025",
    "claude-opus-4-5",
    "claude-opus-4.5",
    "claude-sonnet-4-5",
    "claude-sonnet-4.5",
    "claude-haiku-4-5",
    "claude-haiku-4.5",
)
_NO_XHIGH_CLAUDE_SUBSTRINGS: tuple[str, ...] = (
    "claude-opus-4-6",
    "claude-opus-4.6",
    "claude-sonnet-4-6",
    "claude-sonnet-4.6",
)
_BETWEEN_TOOLS_OFF_CLAUDE_SUBSTRINGS: tuple[str, ...] = (
    "claude-sonnet-5-5",
    "claude-sonnet-5.5",
)
_MANDATORY_THINKING_CLAUDE_SUBSTRINGS: tuple[str, ...] = (
    "claude-fable",
    "claude-mythos",
    "claude-opus-5-5",
    "claude-opus-5.5",
)


def _clamp_effort(
    effort: str,
    supported: Sequence[str],
    overrides: dict[str, str] | None = None,
) -> str:
    """Clamp *effort* onto *supported*: nearest weaker level, else weakest supported."""
    if overrides and effort in overrides and overrides[effort] in supported:
        return overrides[effort]
    if effort in supported:
        return effort
    if effort not in EFFORT_LEVELS or not supported:
        return supported[0] if supported else effort
    # A non-disable effort must never silently collapse to "none" when a weaker
    # non-disable level does not exist (e.g. "minimal" -> "low" on Codex).
    non_disable = [level for level in supported if level != "none"]
    pool = non_disable if (effort != "none" and non_disable) else list(supported)
    idx = EFFORT_LEVELS.index(effort)
    for weaker in range(idx - 1, -1, -1):
        candidate = EFFORT_LEVELS[weaker]
        if candidate in pool:
            return candidate
    for stronger in range(idx + 1, len(EFFORT_LEVELS)):
        candidate = EFFORT_LEVELS[stronger]
        if candidate in pool:
            return candidate
    return pool[0]


def _clamp_for_chat(effort: str, model: str) -> str:
    model_low = model.strip().lower().rsplit("/", 1)[-1]
    for prefixes, supported, overrides in _CHAT_NARROW_MODELS:
        if any(p in model_low for p in prefixes):
            return _clamp_effort(effort, supported, overrides)
    return _clamp_effort(effort, _OPENAI_COMPAT_EFFORTS)


def _clamp_for_codex(effort: str, model: str) -> str:
    model_low = model.strip().lower().rsplit("/", 1)[-1]
    if any(model_low.startswith(p) for p in _CODEX_NO_DISABLE_PREFIXES):
        supported: tuple[str, ...] = _CODEX_NO_DISABLE_EFFORTS
    elif any(model_low.startswith(p) for p in _CODEX_MAX_PREFIXES):
        supported = _CODEX_GPT56_EFFORTS
    else:
        supported = _CODEX_LEGACY_EFFORTS
    return _clamp_effort(effort, supported, {"minimal": "low"})


def _infer_api_mode(request: dict[str, Any], api_mode: str) -> str:
    mode = api_mode.strip().lower()
    if mode:
        return mode
    if isinstance(request.get("input"), list):
        return "codex_responses"
    if "thinking" in request or "output_config" in request:
        return "anthropic_messages"
    tools = request.get("tools")
    if isinstance(tools, list) and any(isinstance(t, dict) and "input_schema" in t for t in tools):
        return "anthropic_messages"
    return "chat_completions"


def _strip_output_config_effort(updated: dict[str, Any]) -> None:
    out_cfg = updated.get("output_config")
    if isinstance(out_cfg, dict) and "effort" in out_cfg:
        new_out_cfg = {k: v for k, v in out_cfg.items() if k != "effort"}
        if new_out_cfg:
            updated["output_config"] = new_out_cfg
        else:
            updated.pop("output_config", None)


def _apply_chat_effort(updated: dict[str, Any], effort: str, model: str) -> None:
    clamped = _clamp_for_chat(effort, model)

    if "reasoning_effort" in updated:
        updated["reasoning_effort"] = clamped
        return

    extra_body = updated.get("extra_body")
    if isinstance(extra_body, dict):
        if "reasoning_effort" in extra_body:
            new_eb = dict(extra_body)
            new_eb["reasoning_effort"] = clamped
            updated["extra_body"] = new_eb
            return
        reasoning = extra_body.get("reasoning")
        if isinstance(reasoning, dict):
            new_eb = dict(extra_body)
            new_reasoning = dict(reasoning)
            if clamped == "none":
                if "enabled" in new_reasoning:
                    new_reasoning = {"enabled": False}
                else:
                    new_reasoning["effort"] = "none"
            else:
                new_reasoning["effort"] = clamped
                if new_reasoning.get("enabled") is False:
                    new_reasoning["enabled"] = True
            new_eb["reasoning"] = new_reasoning
            updated["extra_body"] = new_eb
            return

    updated["reasoning_effort"] = clamped


def _apply_codex_effort(updated: dict[str, Any], effort: str, model: str) -> None:
    clamped = _clamp_for_codex(effort, model)
    if clamped == "none":
        updated["reasoning"] = {"effort": "none"}
        return
    existing = updated.get("reasoning")
    new_reasoning = dict(existing) if isinstance(existing, dict) else {}
    new_reasoning["effort"] = clamped
    updated["reasoning"] = new_reasoning


def _forbids_sampling_params(model: str) -> bool:
    """Return True for Claude 4.7+ models that reject temperature, top_p, and top_k."""
    model_low = model.strip().lower()
    if "claude" not in model_low:
        return False
    return not any(
        sub in model_low
        for sub in (*_LEGACY_MANUAL_CLAUDE_SUBSTRINGS, *_NO_XHIGH_CLAUDE_SUBSTRINGS)
    )


def _is_anthropic_adaptive(model: str, existing_thinking: Any) -> bool:
    """Classify adaptive vs legacy manual thinking using *model* first, then wire shape."""
    model_low = model.strip().lower()
    if model_low:
        if "kimi" in model_low or "moonshot" in model_low:
            return True
        if "claude" in model_low:
            return not any(sub in model_low for sub in _LEGACY_MANUAL_CLAUDE_SUBSTRINGS)
        return False

    if isinstance(existing_thinking, dict):
        t_type = existing_thinking.get("type")
        if t_type == "adaptive":
            return True
        if t_type == "enabled" and "budget_tokens" in existing_thinking:
            return False
    return False


def _apply_anthropic_effort(updated: dict[str, Any], effort: str, model: str) -> None:
    existing_thinking = updated.get("thinking")
    if effort == "none":
        model_low = model.strip().lower()
        if any(sub in model_low for sub in _BETWEEN_TOOLS_OFF_CLAUDE_SUBSTRINGS):
            updated["thinking"] = {"type": "between_tools"}
        elif any(sub in model_low for sub in _MANDATORY_THINKING_CLAUDE_SUBSTRINGS):
            updated.pop("thinking", None)
        elif _is_anthropic_adaptive(model, existing_thinking):
            updated["thinking"] = {"type": "disabled"}
        else:
            updated.pop("thinking", None)
        _strip_output_config_effort(updated)
        return

    if _is_anthropic_adaptive(model, existing_thinking):
        mapped = _ANTHROPIC_ADAPTIVE_MAP.get(effort, "medium")
        model_low = model.strip().lower()
        if mapped == "xhigh" and any(sub in model_low for sub in _NO_XHIGH_CLAUDE_SUBSTRINGS):
            mapped = "max"
        existing_display = (
            existing_thinking.get("display") if isinstance(existing_thinking, dict) else None
        )
        display = existing_display if isinstance(existing_display, str) else "summarized"
        updated["thinking"] = {"type": "adaptive", "display": display}
        existing_out = updated.get("output_config")
        new_out = dict(existing_out) if isinstance(existing_out, dict) else {}
        new_out["effort"] = mapped
        updated["output_config"] = new_out
        return

    # Legacy manual thinking (budget_tokens)
    budget = _ANTHROPIC_THINKING_BUDGET.get(effort, 8000)
    updated["thinking"] = {"type": "enabled", "budget_tokens": budget}
    _strip_output_config_effort(updated)
    updated["temperature"] = 1
    current_max = updated.get("max_tokens")
    if isinstance(current_max, int) and current_max < budget + 4096:
        updated["max_tokens"] = budget + 4096


def _disable_tools(updated: dict[str, Any], none_choice: Any) -> None:
    """Forbid tool calls while keeping non-empty `tools` intact to preserve prompt caches."""
    if updated.get("tools"):
        updated["tool_choice"] = none_choice
    else:
        updated.pop("tool_choice", None)


def apply_override_to_request(
    request: dict[str, Any],
    override: TurnOverride,
    *,
    api_mode: str = "",
    model: str = "",
) -> tuple[dict[str, Any], bool]:
    """Return a shallow-copied request with *override* shaped for *api_mode*."""
    if override.is_empty:
        return request, False

    updated = dict(request)
    effective_mode = _infer_api_mode(updated, api_mode)

    if override.model is not None:
        updated["model"] = override.model

    effective_model = str(override.model or updated.get("model") or model or "")

    if effective_mode == "codex_responses":
        if override.tools is False:
            _disable_tools(updated, "none")
        if override.max_tokens is not None:
            updated["max_output_tokens"] = override.max_tokens
        if override.reasoning_effort is not None:
            _apply_codex_effort(updated, override.reasoning_effort, effective_model)
        if override.temperature is not None:
            updated["temperature"] = override.temperature
        return updated, updated != request

    if effective_mode == "anthropic_messages":
        if override.tools is False:
            _disable_tools(updated, {"type": "none"})
        if override.max_tokens is not None:
            updated["max_tokens"] = override.max_tokens
        if override.reasoning_effort is not None:
            _apply_anthropic_effort(updated, override.reasoning_effort, effective_model)
        if _forbids_sampling_params(effective_model):
            for param in ("temperature", "top_p", "top_k"):
                updated.pop(param, None)
        elif override.temperature is not None:
            thinking = updated.get("thinking")
            manual_thinking_active = (
                isinstance(thinking, dict) and thinking.get("type") == "enabled"
            )
            if not manual_thinking_active:
                updated["temperature"] = override.temperature
        return updated, updated != request

    # Default: chat_completions (OpenAI-compatible, OpenRouter, xAI, Ollama, custom proxies)
    if override.tools is False:
        _disable_tools(updated, "none")
    if override.max_tokens is not None:
        key = "max_output_tokens" if "max_output_tokens" in updated else "max_tokens"
        updated[key] = override.max_tokens
    if override.reasoning_effort is not None:
        _apply_chat_effort(updated, override.reasoning_effort, effective_model)
    if override.temperature is not None:
        updated["temperature"] = override.temperature
    return updated, updated != request
