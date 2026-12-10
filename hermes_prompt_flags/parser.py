"""Pure CLI-style prompt flag parser and user-message fallback stripper."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .models import EFFORT_LEVELS, ParseResult, PluginSettings, TurnOverride

_TOKEN_RE = re.compile(r"\S+")
_EFFORT_SET = frozenset(EFFORT_LEVELS)
_TEXT_PART_TYPES: frozenset[str] = frozenset({"text", "input_text"})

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


@dataclass(frozen=True)
class _ParsedToken:
    label: str
    override: TurnOverride | None  # None means recognized-but-disallowed (ignored)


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
) -> _ParsedToken | None:
    """Recognize one built-in flag or configured preset; unknown returns None.

    A disallowed ad-hoc ``--model=<id>`` returns ``_ParsedToken(label, override=None)`` so
    adjacent allowed flags (e.g. ``--model=blocked --xhigh``) are still parsed cleanly.
    """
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
                return _ParsedToken(f"--effort={level}", TurnOverride(reasoning_effort=level))
            return None
        if key_low == "model":
            model_id = value.strip()
            if not model_id:
                return None
            label = f"--model={model_id}"
            if settings.is_adhoc_model_allowed(model_id):
                return _ParsedToken(label, TurnOverride(model=model_id))
            return _ParsedToken(label, None)
        return None

    name_low = body.lower()
    if name_low in _EFFORT_SET:
        return _ParsedToken(f"--{name_low}", TurnOverride(reasoning_effort=name_low))
    if name_low == "notools":
        return _ParsedToken("--notools", TurnOverride(tools=False))

    preset = settings.presets.get(name_low)
    if preset is not None:
        return _ParsedToken(f"--{preset.name}", preset.override)

    return None


def _inside_unclosed_code_fence(text: str, position: int) -> bool:
    """Return True if *position* sits inside an unclosed ``` or ~~~ code fence."""
    prefix = text[:position]
    return (prefix.count("```") % 2 == 1) or (prefix.count("~~~") % 2 == 1)


def parse_prompt_flags(text: str, settings: PluginSettings) -> ParseResult:
    """Parse leading and trailing known flags from *text* without touching prose or code.

    Invariants:
    - Slash commands (starting with '/') pass through untouched.
    - Unknown flags pass through untouched.
    - Disallowed ad-hoc '--model=<id>' flags are ignored without blocking adjacent flags;
      when only disallowed flags appear with text, the original text passes through untouched.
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

    prefix_matches: list[_ParsedToken] = []
    left = 0
    while left < len(tokens):
        parsed = _parse_single_token(tokens[left].group(0), settings)
        if parsed is None:
            break
        prefix_matches.append(parsed)
        left += 1

    suffix_matches_rev: list[_ParsedToken] = []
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
    matched_labels: list[str] = []
    ignored_labels: list[str] = []
    for item in all_matches:
        if item.override is None:
            ignored_labels.append(item.label)
        else:
            combined = combined.merged_with(item.override)
            matched_labels.append(item.label)

    # If every recognized token was a disallowed ad-hoc --model and prompt text remains,
    # leave the original message untouched so nothing is silently stripped without effect.
    if combined.is_empty and left <= right:
        return ParseResult(
            cleaned_text=text,
            override=TurnOverride(),
            ignored_flags=tuple(ignored_labels),
            flag_only=False,
        )

    if left > right:
        return ParseResult(
            cleaned_text="",
            override=combined,
            matched_flags=tuple(matched_labels),
            ignored_flags=tuple(ignored_labels),
            flag_only=True,
        )

    cleaned = text[tokens[left].start() : tokens[right].end()]
    return ParseResult(
        cleaned_text=cleaned,
        override=combined,
        matched_flags=tuple(matched_labels),
        ignored_flags=tuple(ignored_labels),
        flag_only=False,
    )


def _message_list_key(request: dict[str, Any]) -> str | None:
    if isinstance(request.get("messages"), list):
        return "messages"
    if isinstance(request.get("input"), list):
        return "input"
    return None


def _is_empty_or_tool_result_only(content: Any) -> bool:
    """Return True for empty list or Anthropic tool_result-only user messages."""
    if not isinstance(content, list):
        return False
    if not content:
        return True
    return all(isinstance(part, dict) and part.get("type") == "tool_result" for part in content)


def _last_user_index(messages: list[Any]) -> int | None:
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if (
            isinstance(msg, dict)
            and msg.get("role") == "user"
            and not _is_empty_or_tool_result_only(msg.get("content"))
        ):
            return idx
    return None


def _replace_user_content(
    request: dict[str, Any],
    key: str,
    idx: int,
    new_content: Any,
) -> dict[str, Any]:
    new_messages = list(request[key])
    new_msg = dict(new_messages[idx])
    new_msg["content"] = new_content
    new_messages[idx] = new_msg
    updated = dict(request)
    updated[key] = new_messages
    return updated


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

    content = messages[idx].get("content")
    if isinstance(content, str):
        parsed = parse_prompt_flags(content, settings)
        if parsed.override.is_empty or parsed.flag_only:
            return request, None
        return _replace_user_content(request, key, idx, parsed.cleaned_text), parsed

    if isinstance(content, list):
        has_media = any(
            isinstance(part, dict) and str(part.get("type") or "") not in ("", *_TEXT_PART_TYPES)
            for part in content
        )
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
        if parsed.override.is_empty or (parsed.flag_only and not has_media):
            return request, None

        new_content = list(content)
        new_part = dict(content[target_part_idx])
        new_part["text"] = parsed.cleaned_text
        new_content[target_part_idx] = new_part
        return _replace_user_content(request, key, idx, new_content), parsed

    return request, None
