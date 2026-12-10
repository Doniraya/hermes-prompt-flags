"""Tests for provider wire-shaping and fallback user-message stripping seams (Q5, Q7, Q10)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from hermes_prompt_flags.models import TurnOverride
from hermes_prompt_flags.parser import strip_flags_from_last_user_message
from hermes_prompt_flags.wire import apply_override_to_request
from tests.conftest import make_settings


def test_chat_completions_preserves_existing_effort_carrier_style() -> None:
    # 1) Top-level reasoning_effort
    req_top: dict[str, Any] = {
        "model": "openai/gpt-5.4",
        "messages": [{"role": "user", "content": "Hi"}],
        "reasoning_effort": "medium",
    }
    snap = deepcopy(req_top)
    out_top, changed = apply_override_to_request(
        req_top, TurnOverride(reasoning_effort="xhigh"), api_mode="chat_completions"
    )
    assert changed is True
    assert out_top["reasoning_effort"] == "xhigh"
    assert "extra_body" not in out_top
    assert req_top == snap  # original not mutated

    # 2) extra_body.reasoning_effort
    req_eb_flat: dict[str, Any] = {
        "model": "custom-model",
        "messages": [{"role": "user", "content": "Hi"}],
        "extra_body": {"reasoning_effort": "low", "other": 1},
    }
    out_flat, _ = apply_override_to_request(
        req_eb_flat, TurnOverride(reasoning_effort="high"), api_mode="chat_completions"
    )
    assert out_flat["extra_body"]["reasoning_effort"] == "high"
    assert out_flat["extra_body"]["other"] == 1
    assert "reasoning_effort" not in out_flat

    # 3) extra_body.reasoning.effort (OpenRouter style)
    req_eb_nested: dict[str, Any] = {
        "model": "openrouter/model",
        "messages": [{"role": "user", "content": "Hi"}],
        "extra_body": {"reasoning": {"enabled": True, "effort": "medium"}},
    }
    out_nested, _ = apply_override_to_request(
        req_eb_nested, TurnOverride(reasoning_effort="xhigh"), api_mode="chat_completions"
    )
    assert out_nested["extra_body"]["reasoning"] == {"enabled": True, "effort": "xhigh"}

    out_nested_none, _ = apply_override_to_request(
        req_eb_nested, TurnOverride(reasoning_effort="none"), api_mode="chat_completions"
    )
    assert out_nested_none["extra_body"]["reasoning"] == {"enabled": False}

    # 4) Fallback when no carrier is present
    req_bare: dict[str, Any] = {
        "model": "gpt-5.4",
        "messages": [{"role": "user", "content": "Hi"}],
    }
    out_bare, _ = apply_override_to_request(
        req_bare, TurnOverride(reasoning_effort="low"), api_mode="chat_completions"
    )
    assert out_bare["reasoning_effort"] == "low"

    # 5) Local chat_completions effort clamping for narrow model ladders
    req_glm: dict[str, Any] = {
        "model": "zai/glm-5.2",
        "messages": [{"role": "user", "content": "Hi"}],
    }
    out_glm, _ = apply_override_to_request(
        req_glm, TurnOverride(reasoning_effort="xhigh"), api_mode="chat_completions"
    )
    assert out_glm["reasoning_effort"] == "max"

    req_kimi: dict[str, Any] = {
        "model": "moonshot/kimi-k2.5",
        "messages": [{"role": "user", "content": "Hi"}],
    }
    out_kimi, _ = apply_override_to_request(
        req_kimi, TurnOverride(reasoning_effort="xhigh"), api_mode="chat_completions"
    )
    assert out_kimi["reasoning_effort"] == "high"


def test_codex_responses_shapes_reasoning_and_clamps_wire_levels() -> None:
    req: dict[str, Any] = {
        "model": "gpt-5.4",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Hi"}]}],
        "reasoning": {"effort": "medium", "summary": "auto"},
    }
    out, changed = apply_override_to_request(
        req,
        TurnOverride(reasoning_effort="xhigh", max_tokens=2048),
        api_mode="codex_responses",
    )
    assert changed is True
    assert out["reasoning"] == {"effort": "xhigh", "summary": "auto"}
    assert out["max_output_tokens"] == 2048

    # Codex rejects minimal -> clamps to low
    out_min, _ = apply_override_to_request(
        req, TurnOverride(reasoning_effort="minimal"), api_mode="codex_responses"
    )
    assert out_min["reasoning"]["effort"] == "low"

    # Codex legacy model (5.4) clamps max -> xhigh
    out_max_legacy, _ = apply_override_to_request(
        req, TurnOverride(reasoning_effort="max"), api_mode="codex_responses"
    )
    assert out_max_legacy["reasoning"]["effort"] == "xhigh"

    # Codex none clears summary cleanly
    out_none, _ = apply_override_to_request(
        req, TurnOverride(reasoning_effort="none"), api_mode="codex_responses"
    )
    assert out_none["reasoning"] == {"effort": "none"}

    # GPT-6 Astra rejects none -> clamps to low
    req_astra: dict[str, Any] = {
        "model": "gpt-6-astra",
        "input": [{"role": "user", "content": "Hi"}],
    }
    out_astra, _ = apply_override_to_request(
        req_astra, TurnOverride(reasoning_effort="none"), api_mode="codex_responses"
    )
    assert out_astra["reasoning"]["effort"] == "low"


def test_anthropic_messages_handles_none_adaptive_legacy_and_model_switches() -> None:
    req_adaptive: dict[str, Any] = {
        "model": "claude-opus-4-7",
        "messages": [{"role": "user", "content": "Hi"}],
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "medium"},
        "max_tokens": 16000,
    }
    # none removes thinking and output_config.effort
    out_none, changed = apply_override_to_request(
        req_adaptive, TurnOverride(reasoning_effort="none"), api_mode="anthropic_messages"
    )
    assert changed is True
    assert "thinking" not in out_none
    assert "output_config" not in out_none

    # xhigh on Claude 4.7 stays xhigh
    out_xhigh, _ = apply_override_to_request(
        req_adaptive, TurnOverride(reasoning_effort="xhigh"), api_mode="anthropic_messages"
    )
    assert out_xhigh["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert out_xhigh["output_config"] == {"effort": "xhigh"}

    # xhigh on Claude 4.6 downgrades to max
    req_46 = {**req_adaptive, "model": "claude-opus-4-6"}
    out_46, _ = apply_override_to_request(
        req_46, TurnOverride(reasoning_effort="xhigh"), api_mode="anthropic_messages"
    )
    assert out_46["output_config"] == {"effort": "max"}

    # Switching from adaptive Claude 4.7 to legacy Claude 4.5 uses manual budget_tokens
    out_to_legacy, _ = apply_override_to_request(
        req_adaptive,
        TurnOverride(model="claude-sonnet-4-5", reasoning_effort="high"),
        api_mode="anthropic_messages",
    )
    assert out_to_legacy["thinking"] == {"type": "enabled", "budget_tokens": 16000}
    assert "output_config" not in out_to_legacy
    assert out_to_legacy["max_tokens"] >= 16000 + 4096
    assert out_to_legacy["temperature"] == 1

    # Switching from legacy Claude 4.5 to adaptive Claude 4.7 uses adaptive thinking
    req_legacy: dict[str, Any] = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "Hi"}],
        "thinking": {"type": "enabled", "budget_tokens": 8000},
        "max_tokens": 16000,
    }
    out_to_adaptive, _ = apply_override_to_request(
        req_legacy,
        TurnOverride(model="claude-opus-4-7", reasoning_effort="xhigh"),
        api_mode="anthropic_messages",
    )
    assert out_to_adaptive["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert out_to_adaptive["output_config"] == {"effort": "xhigh"}


def test_notools_sets_tool_choice_none_and_preserves_tools_across_api_modes() -> None:
    # chat_completions with tools: keep tools (preserves prompt cache), set tool_choice="none"
    req_chat: dict[str, Any] = {
        "model": "gpt-5.4",
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [{"type": "function", "function": {"name": "terminal"}}],
        "tool_choice": "auto",
    }
    out_chat, changed = apply_override_to_request(
        req_chat,
        TurnOverride(model="gemini-3.8-flash", tools=False, temperature=0.3, max_tokens=512),
        api_mode="chat_completions",
    )
    assert changed is True
    assert out_chat["model"] == "gemini-3.8-flash"
    assert out_chat["tools"] == req_chat["tools"]
    assert out_chat["tool_choice"] == "none"
    assert out_chat["temperature"] == 0.3
    assert out_chat["max_tokens"] == 512

    # codex_responses with tools: keep tools, set tool_choice="none"
    req_codex: dict[str, Any] = {
        "model": "gpt-5.4",
        "input": [{"role": "user", "content": "Hi"}],
        "tools": [{"type": "function", "name": "terminal"}],
        "tool_choice": "auto",
    }
    out_codex, _ = apply_override_to_request(
        req_codex, TurnOverride(tools=False), api_mode="codex_responses"
    )
    assert out_codex["tools"] == req_codex["tools"]
    assert out_codex["tool_choice"] == "none"

    # anthropic_messages with tools: keep tools, set tool_choice={"type": "none"}
    # (also works when api_mode is inferred from Anthropic tool input_schema)
    req_anth: dict[str, Any] = {
        "model": "claude-opus-4-7",
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [{"name": "terminal", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "auto"},
    }
    out_anth, _ = apply_override_to_request(
        req_anth, TurnOverride(tools=False), api_mode="anthropic_messages"
    )
    assert out_anth["tools"] == req_anth["tools"]
    assert out_anth["tool_choice"] == {"type": "none"}

    out_anth_inferred, _ = apply_override_to_request(req_anth, TurnOverride(tools=False))
    assert out_anth_inferred["tool_choice"] == {"type": "none"}

    # Request without tools (or empty tools): remove tool_choice cleanly across all modes
    for mode, base in (
        ("chat_completions", {"model": "gpt-5.4", "messages": [{"role": "user", "content": "Hi"}]}),
        ("codex_responses", {"model": "gpt-5.4", "input": [{"role": "user", "content": "Hi"}]}),
        (
            "anthropic_messages",
            {"model": "claude-opus-4-7", "messages": [{"role": "user", "content": "Hi"}]},
        ),
    ):
        req_absent: dict[str, Any] = {**base, "tool_choice": "auto"}
        out_absent, _ = apply_override_to_request(
            req_absent, TurnOverride(tools=False), api_mode=mode
        )
        assert "tools" not in out_absent
        assert "tool_choice" not in out_absent

        req_empty: dict[str, Any] = {**base, "tools": [], "tool_choice": "auto"}
        out_empty, _ = apply_override_to_request(
            req_empty, TurnOverride(tools=False), api_mode=mode
        )
        assert "tool_choice" not in out_empty


def test_fallback_strips_flags_from_last_user_message_safely() -> None:
    cfg = make_settings()

    # Plain string user message in chat_completions
    req: dict[str, Any] = {
        "messages": [
            {"role": "user", "content": "--low older turn"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "--xhigh --notools Current question"},
        ]
    }
    updated, parsed = strip_flags_from_last_user_message(req, cfg)
    assert parsed is not None
    assert parsed.override.reasoning_effort == "xhigh"
    assert parsed.override.tools is False
    assert updated["messages"][-1]["content"] == "Current question"
    assert updated["messages"][0]["content"] == "--low older turn"

    # Flag-only text-only message passes through safely without creating an empty user message
    req_flag_only: dict[str, Any] = {
        "messages": [{"role": "user", "content": "--xhigh"}],
    }
    updated_fo, parsed_fo = strip_flags_from_last_user_message(req_flag_only, cfg)
    assert parsed_fo is None
    assert updated_fo["messages"][0]["content"] == "--xhigh"

    # Multimodal message with image + flag-only caption strips caption cleanly
    req_media: dict[str, Any] = {
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "\u2014fast"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAA"},
                ],
            }
        ]
    }
    updated_media, parsed_media = strip_flags_from_last_user_message(req_media, cfg)
    assert parsed_media is not None
    assert parsed_media.override.model == "gemini-3.8-flash"
    assert updated_media["input"][0]["content"][0]["text"] == ""
