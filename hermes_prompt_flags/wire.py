"""Provider wire-shaping adapter and fallback user-message flag stripper."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .models import EFFORT_LEVELS, ParseResult, PluginSettings, TurnOverride
from .parser import parse_prompt_flags

_OPENAI_COMPAT_EFFORTS: tuple[str, ...] = EFFORT_LEVELS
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
_TEXT_PART_TYPES: frozenset[str] = frozenset({"text", "input_text"})


def _local_clamp_effort(
    effort: str,
    supported: Sequence[str],
    overrides: dict[str, str] | None = None,
) -> str:
    """Nearest weaker level on EFFORT_LEVELS; if none weaker, weakest supported."""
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


def _clamp_for_chat(effort: str, model: str, base_url: str) -> str:
    """Use Hermes' canonical clamp_effort when importable, else local ladder clamping."""
    try:
        from agent.reasoning_effort import (  # type: ignore[import-not-found]
            chat_endpoint_efforts,
            clamp_effort,
            route_effort_overrides,
        )

        supported = chat_endpoint_efforts(model, base_url)
        overrides = route_effort_overrides("custom", model, base_url)
        result = clamp_effort(effort, supported, overrides)
        if isinstance(result, str) and result:
            return result
    except Exception:
        pass
    return _local_clamp_effort(effort, _OPENAI_COMPAT_EFFORTS)


def _clamp_for_codex(effort: str, model: str) -> str:
    model_low = model.strip().lower().rsplit("/", 1)[-1]
    if any(model_low.startswith(p) for p in _CODEX_NO_DISABLE_PREFIXES):
        supported: tuple[str, ...] = _CODEX_NO_DISABLE_EFFORTS
    elif any(model_low.startswith(p) for p in _CODEX_MAX_PREFIXES):
        supported = _CODEX_GPT56_EFFORTS
    else:
        supported = _CODEX_LEGACY_EFFORTS

    codex_overrides = {"minimal": "low"}
    try:
        from agent.reasoning_effort import clamp_effort

        result = clamp_effort(effort, supported, codex_overrides)
        if isinstance(result, str) and result:
            return result
    except Exception:
        pass
    return _local_clamp_effort(effort, supported, codex_overrides)


def _infer_api_mode(request: dict[str, Any], api_mode: str) -> str:
    mode = api_mode.strip().lower()
    if mode:
        return mode
    if isinstance(request.get("input"), list):
        return "codex_responses"
    if "thinking" in request or "output_config" in request:
        return "anthropic_messages"
    return "chat_completions"


def _apply_chat_effort(updated: dict[str, Any], effort: str, model: str, base_url: str) -> None:
    clamped = _clamp_for_chat(effort, model, base_url)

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


def _is_anthropic_adaptive(model: str, existing_thinking: Any) -> bool:
    if isinstance(existing_thinking, dict):
        t_type = existing_thinking.get("type")
        if t_type == "enabled" and "budget_tokens" in existing_thinking:
            return False
        if t_type == "adaptive":
            return True

    model_low = model.strip().lower()
    if "kimi" in model_low or "moonshot" in model_low:
        return True
    if "claude" not in model_low:
        return False
    return not any(sub in model_low for sub in _LEGACY_MANUAL_CLAUDE_SUBSTRINGS)


def _apply_anthropic_effort(updated: dict[str, Any], effort: str, model: str) -> None:
    if effort == "none":
        updated.pop("thinking", None)
        out_cfg = updated.get("output_config")
        if isinstance(out_cfg, dict):
            new_out_cfg = {k: v for k, v in out_cfg.items() if k != "effort"}
            if new_out_cfg:
                updated["output_config"] = new_out_cfg
            else:
                updated.pop("output_config", None)
        return

    existing_thinking = updated.get("thinking")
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
    out_cfg = updated.get("output_config")
    if isinstance(out_cfg, dict) and "effort" in out_cfg:
        new_out_cfg = {k: v for k, v in out_cfg.items() if k != "effort"}
        if new_out_cfg:
            updated["output_config"] = new_out_cfg
        else:
            updated.pop("output_config", None)
    updated["temperature"] = 1
    current_max = updated.get("max_tokens")
    if isinstance(current_max, int) and current_max < budget + 4096:
        updated["max_tokens"] = budget + 4096


def apply_override_to_request(
    request: dict[str, Any],
    override: TurnOverride,
    *,
    api_mode: str = "",
    model: str = "",
    base_url: str = "",
) -> tuple[dict[str, Any], bool]:
    """Return a shallow-copied request with *override* shaped for *api_mode*."""
    if override.is_empty:
        return request, False

    updated = dict(request)
    effective_mode = _infer_api_mode(updated, api_mode)

    if override.model is not None:
        updated["model"] = override.model

    effective_model = str(override.model or updated.get("model") or model or "")

    if override.tools is False:
        updated.pop("tools", None)
        updated.pop("tool_choice", None)

    if override.max_tokens is not None:
        if effective_mode == "codex_responses" or "max_output_tokens" in updated:
            updated["max_output_tokens"] = override.max_tokens
        else:
            updated["max_tokens"] = override.max_tokens

    if override.reasoning_effort is not None:
        if effective_mode == "codex_responses":
            _apply_codex_effort(updated, override.reasoning_effort, effective_model)
        elif effective_mode == "anthropic_messages":
            _apply_anthropic_effort(updated, override.reasoning_effort, effective_model)
        else:
            _apply_chat_effort(updated, override.reasoning_effort, effective_model, base_url)

    if override.temperature is not None:
        # Preserve Anthropic manual-thinking requirement (temperature=1) when active.
        thinking = updated.get("thinking")
        manual_thinking_active = (
            effective_mode == "anthropic_messages"
            and isinstance(thinking, dict)
            and thinking.get("type") == "enabled"
        )
        if not manual_thinking_active:
            updated["temperature"] = override.temperature

    return updated, True


def _message_list_key(request: dict[str, Any]) -> str | None:
    if isinstance(request.get("messages"), list):
        return "messages"
    if isinstance(request.get("input"), list):
        return "input"
    return None


def _last_user_index(messages: list[Any]) -> int | None:
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, dict) and msg.get("role") == "user":
            return idx
    return None


def extract_last_user_snapshot(request: dict[str, Any]) -> tuple[str, bool]:
    """Extract (text, has_media) from the latest user message in *request*."""
    key = _message_list_key(request)
    if key is None:
        return "", False
    messages = request[key]
    idx = _last_user_index(messages)
    if idx is None:
        return "", False

    content = messages[idx].get("content")
    if isinstance(content, str):
        return content, False
    if isinstance(content, list):
        text_parts: list[str] = []
        has_media = False
        for part in content:
            if not isinstance(part, dict):
                continue
            p_type = str(part.get("type") or "")
            if p_type in _TEXT_PART_TYPES and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            elif p_type:
                has_media = True
        return "\n".join(text_parts), has_media
    return "", False


def strip_flags_from_last_user_message(
    request: dict[str, Any],
    settings: PluginSettings,
) -> tuple[dict[str, Any], ParseResult | None]:
    """Fallback parser for CLI / Web / busy-queue turns where gateway hook did not run.

    Never mutates *request* in-place, and never produces an empty user message for a
    flag-only text-only prompt.
    """
    if not settings.enabled:
        return request, None

    key = _message_list_key(request)
    if key is None:
        return request, None
    messages = request[key]
    idx = _last_user_index(messages)
    if idx is None:
        return request, None

    msg = messages[idx]
    content = msg.get("content")

    if isinstance(content, str):
        parsed = parse_prompt_flags(content, settings)
        if parsed.override.is_empty or parsed.flag_only:
            return request, None
        new_messages = list(messages)
        new_msg = dict(msg)
        new_msg["content"] = parsed.cleaned_text
        new_messages[idx] = new_msg
        updated = dict(request)
        updated[key] = new_messages
        return updated, parsed

    if isinstance(content, list):
        has_media = any(
            isinstance(part, dict)
            and str(part.get("type") or "") not in ("", *_TEXT_PART_TYPES)
            for part in content
        )
        # Find the last text block to strip flags from without touching attachment refs.
        target_part_idx: int | None = None
        for p_idx in range(len(content) - 1, -1, -1):
            part = content[p_idx]
            if (
                isinstance(part, dict)
                and str(part.get("type") or "") in _TEXT_PART_TYPES
                and isinstance(part.get("text"), str)
                and part["text"].strip()
            ):
                target_part_idx = p_idx
                break
        if target_part_idx is None:
            return request, None

        raw_text = content[target_part_idx]["text"]
        parsed = parse_prompt_flags(raw_text, settings)
        if parsed.override.is_empty:
            return request, None
        if parsed.flag_only and not has_media:
            return request, None

        new_content = list(content)
        new_part = dict(content[target_part_idx])
        new_part["text"] = parsed.cleaned_text
        new_content[target_part_idx] = new_part

        new_messages = list(messages)
        new_msg = dict(msg)
        new_msg["content"] = new_content
        new_messages[idx] = new_msg
        updated = dict(request)
        updated[key] = new_messages
        return updated, parsed

    return request, None
