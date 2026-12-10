"""Pure CLI-style prompt flag parser for hermes-prompt-flags."""

from __future__ import annotations

import re

from .models import EFFORT_LEVELS, ParseResult, PluginSettings, TurnOverride

_TOKEN_RE = re.compile(r"\S+")
_EFFORT_SET = frozenset(EFFORT_LEVELS)

# Mobile keyboards (iOS/Android) auto-convert "--" into an em-dash ("\u2014"),
# en-dash ("\u2013"), or doubled dash forms.
_MOBILE_DASH_PREFIXES: tuple[str, ...] = (
    "\u2014\u2014",
    "\u2013\u2013",
    "\u2014-",
    "-\u2014",
    "\u2013-",
    "-\u2013",
    "\u2014",
    "\u2013",
)


def _normalize_flag_token(raw_token: str) -> str | None:
    """Normalize a candidate flag token to start with '--', or return None if not a flag."""
    if not raw_token or raw_token.startswith("`") or raw_token.endswith("`"):
        return None
    if raw_token.startswith("--"):
        body = raw_token[2:]
        return f"--{body}" if body and not body.startswith("-") else None
    for prefix in _MOBILE_DASH_PREFIXES:
        if raw_token.startswith(prefix):
            body = raw_token[len(prefix) :]
            return f"--{body}" if body and not body.startswith("-") else None
    return None


def _parse_single_token(
    raw_token: str,
    settings: PluginSettings,
) -> tuple[str, TurnOverride] | None:
    """Recognize one built-in flag or configured preset; unknown/disallowed returns None."""
    normalized = _normalize_flag_token(raw_token)
    if normalized is None:
        return None

    body = normalized[2:]
    if "=" in body:
        key, value = body.split("=", 1)
        key_low = key.lower()
        if key_low == "effort":
            level = value.strip().lower()
            if level in _EFFORT_SET:
                return (f"--effort={level}", TurnOverride(reasoning_effort=level))
            return None
        if key_low == "model":
            model_id = value.strip()
            if model_id and settings.is_adhoc_model_allowed(model_id):
                return (f"--model={model_id}", TurnOverride(model=model_id))
            return None
        return None

    name_low = body.lower()
    if name_low in _EFFORT_SET:
        return (f"--{name_low}", TurnOverride(reasoning_effort=name_low))
    if name_low == "notools":
        return ("--notools", TurnOverride(tools=False))

    preset = settings.presets.get(name_low)
    if preset is not None:
        return (f"--{preset.name}", preset.to_override())

    return None


def _inside_unclosed_code_fence(text: str, position: int) -> bool:
    """Return True if *position* sits inside an unclosed triple-backtick fence."""
    return text[:position].count("```") % 2 == 1


def parse_prompt_flags(text: str, settings: PluginSettings) -> ParseResult:
    """Parse leading and trailing known flags from *text* without touching prose or code.

    Invariants:
    - Slash commands (starting with '/') pass through untouched.
    - Unknown flags and disallowed '--model' flags pass through untouched.
    - Conflicting flags resolve left-to-right (last flag wins).
    - Internal whitespace, indentation, and markdown formatting are preserved verbatim.
    """
    if not text or not settings.enabled:
        return ParseResult(cleaned_text=text, override=TurnOverride())

    stripped_left = text.lstrip()
    if not stripped_left or stripped_left.startswith("/"):
        return ParseResult(cleaned_text=text, override=TurnOverride())

    tokens = list(_TOKEN_RE.finditer(text))
    if not tokens:
        return ParseResult(cleaned_text=text, override=TurnOverride())

    prefix_matches: list[tuple[str, TurnOverride]] = []
    left = 0
    while left < len(tokens):
        parsed = _parse_single_token(tokens[left].group(0), settings)
        if parsed is None:
            break
        prefix_matches.append(parsed)
        left += 1

    suffix_matches_rev: list[tuple[str, TurnOverride]] = []
    right = len(tokens) - 1
    while right >= left:
        tok = tokens[right]
        if _inside_unclosed_code_fence(text, tok.start()):
            break
        parsed = _parse_single_token(tok.group(0), settings)
        if parsed is None:
            break
        suffix_matches_rev.append(parsed)
        right -= 1

    all_matches = prefix_matches + list(reversed(suffix_matches_rev))
    if not all_matches:
        return ParseResult(cleaned_text=text, override=TurnOverride())

    combined = TurnOverride()
    labels: list[str] = []
    for label, step_override in all_matches:
        combined = combined.merged_with(step_override)
        labels.append(label)

    if left > right:
        return ParseResult(
            cleaned_text="",
            override=combined,
            matched_flags=tuple(labels),
            flag_only=True,
        )

    cleaned = text[tokens[left].start() : tokens[right].end()]
    return ParseResult(
        cleaned_text=cleaned,
        override=combined,
        matched_flags=tuple(labels),
        flag_only=False,
    )
