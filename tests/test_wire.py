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
    # none disables adaptive thinking explicitly on Claude 4.7 and strips output_config.effort
    out_none, changed = apply_override_to_request(
        req_adaptive, TurnOverride(reasoning_effort="none"), api_mode="anthropic_messages"
    )
    assert changed is True
    assert out_none["thinking"] == {"type": "disabled"}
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


def test_anthropic_sampling_params_forbidden_on_claude_47_plus_and_allowed_on_older() -> None:
    # 1) Claude 4.7+ forbids temperature, top_p, and top_k: preset temperature is omitted
    #    and any inherited sampling params on the request are stripped.
    for forbidden_model in (
        "claude-opus-4-7",
        "claude-sonnet-4-7",
        "claude-opus-4-8",
        "claude-opus-5-5",
    ):
        req_47: dict[str, Any] = {
            "model": forbidden_model,
            "messages": [{"role": "user", "content": "Hi"}],
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
        }
        snap = deepcopy(req_47)
        out, changed = apply_override_to_request(
            req_47,
            TurnOverride(reasoning_effort="high", temperature=0.2),
            api_mode="anthropic_messages",
        )
        assert changed is True
        assert "temperature" not in out
        assert "top_p" not in out
        assert "top_k" not in out
        assert req_47 == snap

    # 2) Switching from Claude 4.6 (with inherited sampling params) to Claude 4.7 strips them.
    req_from_46: dict[str, Any] = {
        "model": "claude-opus-4-6",
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0.5,
        "top_p": 0.95,
        "top_k": 50,
    }
    out_switched, _ = apply_override_to_request(
        req_from_46,
        TurnOverride(model="claude-opus-4-7"),
        api_mode="anthropic_messages",
    )
    assert out_switched["model"] == "claude-opus-4-7"
    assert "temperature" not in out_switched
    assert "top_p" not in out_switched
    assert "top_k" not in out_switched

    # 3) Claude 4.6 allows preset temperature and preserves other sampling params.
    out_46, _ = apply_override_to_request(
        req_from_46,
        TurnOverride(reasoning_effort="high", temperature=0.2),
        api_mode="anthropic_messages",
    )
    assert out_46["temperature"] == 0.2
    assert out_46["top_p"] == 0.95
    assert out_46["top_k"] == 50

    # 4) Legacy Claude 4.5: manual thinking forces temperature=1; --none allows preset temperature.
    req_45: dict[str, Any] = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "Hi"}],
        "thinking": {"type": "enabled", "budget_tokens": 8000},
        "max_tokens": 16000,
    }
    out_45_high, _ = apply_override_to_request(
        req_45,
        TurnOverride(reasoning_effort="high", temperature=0.2),
        api_mode="anthropic_messages",
    )
    assert out_45_high["thinking"] == {"type": "enabled", "budget_tokens": 16000}
    assert out_45_high["temperature"] == 1

    out_45_none, _ = apply_override_to_request(
        req_45,
        TurnOverride(reasoning_effort="none", temperature=0.2),
        api_mode="anthropic_messages",
    )
    assert "thinking" not in out_45_none
    assert out_45_none["temperature"] == 0.2


def test_anthropic_none_effort_matches_model_thinking_capabilities() -> None:
    def _base_req(model: str, thinking: dict[str, Any] | None = None) -> dict[str, Any]:
        req: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": "Hi"}],
            "output_config": {"effort": "high", "format": "json"},
        }
        if thinking is not None:
            req["thinking"] = thinking
        return req

    # 1) Adaptive models (Claude 4.6, 4.7, 4.8+, Kimi) disable via {"type": "disabled"}.
    for model in ("claude-opus-4-7", "claude-opus-4-6", "claude-opus-4-8", "kimi-k2.5"):
        out, changed = apply_override_to_request(
            _base_req(model, {"type": "adaptive", "display": "summarized"}),
            TurnOverride(reasoning_effort="none"),
            api_mode="anthropic_messages",
        )
        assert changed is True
        assert out["thinking"] == {"type": "disabled"}
        assert out["output_config"] == {"format": "json"}

    # 2) Claude Sonnet 5.5 uses {"type": "between_tools"} for off (disabled 400s).
    for model in ("claude-sonnet-5-5", "claude-sonnet-5.5"):
        out, _ = apply_override_to_request(
            _base_req(model, {"type": "adaptive", "display": "summarized"}),
            TurnOverride(reasoning_effort="none"),
            api_mode="anthropic_messages",
        )
        assert out["thinking"] == {"type": "between_tools"}
        assert out["output_config"] == {"format": "json"}

    # 3) Mandatory-thinking families must omit thinking (disabled 400s).
    for model in ("claude-opus-5-5", "claude-opus-5.5", "claude-fable", "claude-mythos"):
        out, _ = apply_override_to_request(
            _base_req(model, {"type": "adaptive", "display": "summarized"}),
            TurnOverride(reasoning_effort="none"),
            api_mode="anthropic_messages",
        )
        assert "thinking" not in out
        assert out["output_config"] == {"format": "json"}

    # 4) Legacy manual-thinking models omit thinking on --none.
    out_legacy, _ = apply_override_to_request(
        _base_req("claude-sonnet-4-5", {"type": "enabled", "budget_tokens": 8000}),
        TurnOverride(reasoning_effort="none"),
        api_mode="anthropic_messages",
    )
    assert "thinking" not in out_legacy
    assert out_legacy["output_config"] == {"format": "json"}


def test_apply_override_reports_changed_false_when_request_is_unchanged() -> None:
    # A preset setting only tools=True is a wire no-op across all three api modes.
    for mode, req in (
        (
            "chat_completions",
            {"model": "gpt-5.4", "messages": [{"role": "user", "content": "Hi"}]},
        ),
        (
            "codex_responses",
            {"model": "gpt-5.4", "input": [{"role": "user", "content": "Hi"}]},
        ),
        (
            "anthropic_messages",
            {"model": "claude-opus-4-7", "messages": [{"role": "user", "content": "Hi"}]},
        ),
    ):
        updated, changed = apply_override_to_request(req, TurnOverride(tools=True), api_mode=mode)
        assert changed is False
        assert updated == req

    # Omitted forbidden temperature on Claude 4.7 with no inherited sampling params is also a no-op.
    req_47: dict[str, Any] = {
        "model": "claude-opus-4-7",
        "messages": [{"role": "user", "content": "Hi"}],
    }
    updated_47, changed_47 = apply_override_to_request(
        req_47, TurnOverride(temperature=0.3), api_mode="anthropic_messages"
    )
    assert changed_47 is False
    assert updated_47 == req_47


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


def test_fallback_strips_flags_across_anthropic_tool_result_messages() -> None:
    cfg = make_settings()

    # Anthropic tool-loop call 2+: trailing user message contains only tool_result blocks.
    req: dict[str, Any] = {
        "model": "claude-opus-4-7",
        "messages": [
            {"role": "user", "content": "--xhigh Inspect the logs"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "terminal", "input": {"cmd": "ls"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}],
            },
        ],
    }
    snap = deepcopy(req)
    updated, parsed = strip_flags_from_last_user_message(req, cfg)
    assert parsed is not None
    assert parsed.override.reasoning_effort == "xhigh"
    assert updated["messages"][0]["content"] == "Inspect the logs"
    assert updated["messages"][2] == req["messages"][2]
    assert req == snap  # original request never mutated

    # Trailing empty-list user message is also skipped to locate the human prompt.
    req_empty_list: dict[str, Any] = {
        "model": "claude-opus-4-7",
        "messages": [
            {"role": "user", "content": "--high Check diff"},
            {"role": "user", "content": []},
        ],
    }
    updated_empty, parsed_empty = strip_flags_from_last_user_message(req_empty_list, cfg)
    assert parsed_empty is not None
    assert parsed_empty.override.reasoning_effort == "high"
    assert updated_empty["messages"][0]["content"] == "Check diff"

    # A user message mixing tool_result and human text IS treated as the latest human turn.
    req_mixed: dict[str, Any] = {
        "model": "claude-opus-4-7",
        "messages": [
            {"role": "user", "content": "--low Earlier turn"},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"},
                    {"type": "text", "text": "--high Follow-up instruction"},
                ],
            },
        ],
    }
    updated_mixed, parsed_mixed = strip_flags_from_last_user_message(req_mixed, cfg)
    assert parsed_mixed is not None
    assert parsed_mixed.override.reasoning_effort == "high"
    assert updated_mixed["messages"][0]["content"] == "--low Earlier turn"
    assert updated_mixed["messages"][1]["content"][1]["text"] == "Follow-up instruction"
