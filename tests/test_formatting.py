"""Tests for /flags help, flag-only feedback, and receipt formatting seam (Q7, Q11)."""

from __future__ import annotations

from hermes_prompt_flags.formatting import (
    append_receipt,
    format_flag_only_reply,
    format_flags_help,
    format_receipt,
)
from hermes_prompt_flags.models import PluginSettings, TurnOverride


def _settings(**overrides: object) -> PluginSettings:
    raw: dict[str, object] = {
        "enabled": True,
        "allow_model_override": True,
        "allowed_models": [],
        "presets": {
            "fast": {"model": "gemini-3.8-flash", "reasoning_effort": "low"},
            "chat": {"reasoning_effort": "low", "tools": False},
        },
        "show_receipt": True,
        "locale": "en",
    }
    raw.update(overrides)
    return PluginSettings.from_config(raw.get)


def test_flags_help_en_shows_builtins_model_status_presets_and_examples() -> None:
    text = format_flags_help(_settings(locale="en", allowed_models=["gemini-3.8-flash"]))
    assert "--xhigh" in text
    assert "--effort=<level>" in text
    assert "--notools" in text
    assert "--model=<id>" in text
    assert "gemini-3.8-flash" in text
    assert "--fast" in text
    assert "--chat" in text
    assert "\u2014xhigh" in text  # mobile em-dash example
    assert "caption" in text.lower()


def test_flags_help_ru_renders_russian_copy_and_disabled_model_status() -> None:
    text = format_flags_help(
        _settings(locale="ru", allow_model_override=False, presets={})
    )
    assert "--xhigh" in text
    assert "--notools" in text
    assert "\u2014xhigh" in text
    assert "отключ" in text.lower()
    assert "подпис" in text.lower()


def test_flag_only_reply_explains_missing_prompt_and_includes_usage() -> None:
    reply_en = format_flag_only_reply(("--xhigh",), _settings(locale="en"))
    assert "--xhigh" in reply_en
    assert "--notools" in reply_en

    reply_ru = format_flag_only_reply(("--xhigh",), _settings(locale="ru"))
    assert "--xhigh" in reply_ru
    assert "текст" in reply_ru.lower() or "промпт" in reply_ru.lower()


def test_receipt_formats_compact_line_and_appends_without_duplication() -> None:
    cfg = _settings()
    override = TurnOverride(
        reasoning_effort="xhigh",
        model="claude-opus-4-7",
        tools=False,
    )
    receipt = format_receipt(override, cfg)
    assert receipt == "_\u26a1 claude-opus-4-7 \u00b7 xhigh \u00b7 no-tools_"

    rendered = append_receipt("Here is the answer.", override, cfg)
    expected = "Here is the answer.\n\n_\u26a1 claude-opus-4-7 \u00b7 xhigh \u00b7 no-tools_"
    assert rendered == expected

    # Idempotent if called again on already-receipted text
    assert append_receipt(rendered, override, cfg) == rendered
