"""Tests for the pure prompt flag parser seam (Q2, Q3, Q7, Q8)."""

from __future__ import annotations

import pytest

from hermes_prompt_flags.parser import parse_prompt_flags
from tests.conftest import make_settings


@pytest.mark.parametrize(
    ("flag", "expected_effort"),
    [
        ("--none", "none"),
        ("--minimal", "minimal"),
        ("--low", "low"),
        ("--medium", "medium"),
        ("--high", "high"),
        ("--xhigh", "xhigh"),
        ("--max", "max"),
        ("--effort=high", "high"),
        ("--effort=XHIGH", "xhigh"),
    ],
)
def test_parses_builtin_effort_flags_at_prefix_and_suffix(flag: str, expected_effort: str) -> None:
    cfg = make_settings()

    prefix = parse_prompt_flags(f"{flag} Explain the diff", cfg)
    assert prefix.cleaned_text == "Explain the diff"
    assert prefix.override.reasoning_effort == expected_effort
    assert prefix.flag_only is False

    suffix = parse_prompt_flags(f"Explain the diff {flag}", cfg)
    assert suffix.cleaned_text == "Explain the diff"
    assert suffix.override.reasoning_effort == expected_effort
    assert suffix.flag_only is False


def test_parses_multiple_adjacent_flags_and_notools_and_model() -> None:
    cfg = make_settings()

    res = parse_prompt_flags(
        "--xhigh --notools Summarize this --model=claude-opus-4-7",
        cfg,
    )
    assert res.cleaned_text == "Summarize this"
    assert res.override.reasoning_effort == "xhigh"
    assert res.override.tools is False
    assert res.override.model == "claude-opus-4-7"
    assert res.flag_only is False


def test_normalizes_mobile_em_dash_and_en_dash_prefixes() -> None:
    cfg = make_settings()

    em_prefix = parse_prompt_flags("\u2014xhigh \u2014notools Solve this", cfg)
    assert em_prefix.cleaned_text == "Solve this"
    assert em_prefix.override.reasoning_effort == "xhigh"
    assert em_prefix.override.tools is False

    en_suffix = parse_prompt_flags("Quick summary \u2013fast", cfg)
    assert en_suffix.cleaned_text == "Quick summary"
    assert en_suffix.override.model == "gemini-3.8-flash"
    assert en_suffix.override.reasoning_effort == "low"

    double_em = parse_prompt_flags("\u2014\u2014high Check logs", cfg)
    assert double_em.cleaned_text == "Check logs"
    assert double_em.override.reasoning_effort == "high"


def test_preserves_prose_em_dash_and_unknown_flags_untouched() -> None:
    cfg = make_settings()

    git_msg = "git commit --amend --no-edit"
    res_git = parse_prompt_flags(git_msg, cfg)
    assert res_git.cleaned_text == git_msg
    assert res_git.override.is_empty
    assert res_git.matched_flags == ()

    unknown_prefix = "--amend fix commit message"
    res_unknown = parse_prompt_flags(unknown_prefix, cfg)
    assert res_unknown.cleaned_text == unknown_prefix
    assert res_unknown.override.is_empty

    prose_dash = "\u2014 hello world"
    res_prose = parse_prompt_flags(prose_dash, cfg)
    assert res_prose.cleaned_text == prose_dash
    assert res_prose.override.is_empty

    invalid_effort = "--effort=turbo explain"
    res_invalid = parse_prompt_flags(invalid_effort, cfg)
    assert res_invalid.cleaned_text == invalid_effort
    assert res_invalid.override.is_empty


def test_never_strips_flags_in_middle_of_prose_or_code_blocks() -> None:
    cfg = make_settings()

    mid = "Please compare --low and --xhigh modes for me"
    res_mid = parse_prompt_flags(mid, cfg)
    assert res_mid.cleaned_text == mid
    assert res_mid.override.is_empty

    inline_code = "`--xhigh` explain what this does"
    res_inline = parse_prompt_flags(inline_code, cfg)
    assert res_inline.cleaned_text == inline_code
    assert res_inline.override.is_empty

    fenced = "```bash\n--xhigh\n```"
    res_fenced = parse_prompt_flags(fenced, cfg)
    assert res_fenced.cleaned_text == fenced
    assert res_fenced.override.is_empty

    fenced_suffix = "Run this:\n```sh\nhermes --xhigh\n```"
    res_fs = parse_prompt_flags(fenced_suffix, cfg)
    assert res_fs.cleaned_text == fenced_suffix
    assert res_fs.override.is_empty

    unclosed_tilde = "~~~bash\n--xhigh"
    res_tilde = parse_prompt_flags(unclosed_tilde, cfg)
    assert res_tilde.cleaned_text == unclosed_tilde
    assert res_tilde.override.is_empty


def test_conflicting_flags_last_flag_wins() -> None:
    cfg = make_settings()

    res = parse_prompt_flags("--low Analyze the architecture --xhigh", cfg)
    assert res.cleaned_text == "Analyze the architecture"
    assert res.override.reasoning_effort == "xhigh"

    res_adjacent = parse_prompt_flags("--low --high --none Quick answer", cfg)
    assert res_adjacent.cleaned_text == "Quick answer"
    assert res_adjacent.override.reasoning_effort == "none"

    res_preset_then_flag = parse_prompt_flags("--fast --high Review PR", cfg)
    assert res_preset_then_flag.cleaned_text == "Review PR"
    assert res_preset_then_flag.override.model == "gemini-3.8-flash"
    assert res_preset_then_flag.override.reasoning_effort == "high"


def test_flag_only_message_is_detected() -> None:
    cfg = make_settings()

    res = parse_prompt_flags("--xhigh --notools", cfg)
    assert res.cleaned_text == ""
    assert res.flag_only is True
    assert res.override.reasoning_effort == "xhigh"
    assert res.override.tools is False


def test_model_override_policy_blocks_adhoc_but_allows_adjacent_flags_and_presets() -> None:
    # allow_model_override = False: ad-hoc --model alone passes through untouched.
    restricted = make_settings(allow_model_override=False)
    res_adhoc = parse_prompt_flags("--model=gpt-5.4 Explain", restricted)
    assert res_adhoc.override.model is None
    assert res_adhoc.cleaned_text == "--model=gpt-5.4 Explain"

    # Adjacent allowed flags still apply when --model is disallowed (both prefix and suffix).
    res_prefix_combo = parse_prompt_flags("--model=gpt-5.4 --xhigh Explain", restricted)
    assert res_prefix_combo.cleaned_text == "Explain"
    assert res_prefix_combo.override.model is None
    assert res_prefix_combo.override.reasoning_effort == "xhigh"
    assert res_prefix_combo.ignored_flags == ("--model=gpt-5.4",)

    res_suffix_combo = parse_prompt_flags("Explain --notools --model=gpt-5.4", restricted)
    assert res_suffix_combo.cleaned_text == "Explain"
    assert res_suffix_combo.override.model is None
    assert res_suffix_combo.override.tools is False

    # Preset with model continues to work when allow_model_override=False.
    res_preset = parse_prompt_flags("--fast Explain", restricted)
    assert res_preset.cleaned_text == "Explain"
    assert res_preset.override.model == "gemini-3.8-flash"
    assert res_preset.override.reasoning_effort == "low"

    # allowed_models allowlist: listed model succeeds, unlisted model is ignored.
    allowlisted = make_settings(
        allow_model_override=True,
        allowed_models=["gemini-3.8-flash", "claude-opus-4-7"],
    )
    res_ok = parse_prompt_flags("--model=claude-opus-4-7 Explain", allowlisted)
    assert res_ok.cleaned_text == "Explain"
    assert res_ok.override.model == "claude-opus-4-7"

    res_blocked = parse_prompt_flags("--model=gpt-5.4 Explain", allowlisted)
    assert res_blocked.override.model is None
    assert res_blocked.cleaned_text == "--model=gpt-5.4 Explain"


def test_presets_apply_all_supported_fields_and_preserve_multiline_prompt() -> None:
    cfg = make_settings()

    res = parse_prompt_flags("--chat\nLine 1\n  Line 2\n--deep", cfg)
    assert res.cleaned_text == "Line 1\n  Line 2"
    assert res.override.reasoning_effort == "xhigh"
    assert res.override.tools is False
    assert res.override.temperature == 0.2
    assert res.override.max_tokens == 1024


def test_slash_commands_are_never_parsed_for_flags() -> None:
    cfg = make_settings()

    cmd = "/flags --xhigh"
    res = parse_prompt_flags(cmd, cfg)
    assert res.cleaned_text == cmd
    assert res.override.is_empty
