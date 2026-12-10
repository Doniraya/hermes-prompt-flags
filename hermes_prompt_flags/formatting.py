"""Localized /flags help, flag-only feedback, and turn receipt formatters."""

from __future__ import annotations

from dataclasses import dataclass

from .models import EFFORT_LEVELS, PluginSettings, Preset, TurnOverride


@dataclass(frozen=True)
class _LocaleStrings:
    intro: str
    disabled_notice: str
    builtins_header: str
    effort_line: str
    notools_line: str
    model_line: str
    model_disabled: str
    model_allowlist: str
    model_any: str
    presets_header: str
    presets_none: str
    examples_header: str
    examples: tuple[str, ...]
    flag_only_header: str


_LOCALES: dict[str, _LocaleStrings] = {
    "en": _LocaleStrings(
        intro="Prompt flags (one-shot per turn, placed at the start or end of a message):",
        disabled_notice="(Plugin is currently disabled: enabled=false)",
        builtins_header="Built-in flags:",
        effort_line="- Reasoning effort: {efforts} or --effort=<level>",
        notools_line="- Disable tools: --notools",
        model_line="- Model override: --model=<id> ({policy})",
        model_disabled="disabled in this profile (presets with a model still work)",
        model_allowlist="allowlist: {allowed}",
        model_any="enabled (any model)",
        presets_header="Active presets:",
        presets_none="Active presets: none configured",
        examples_header="Examples:",
        examples=(
            "- --xhigh --notools Explain this diff without running tools",
            "- \u2014xhigh Quick review (mobile em-dash works the same as --)",
            "- Photo or document caption: --high Inspect the diagram in this image",
        ),
        flag_only_header=(
            "Received flags only ({flags}) with no prompt text. "
            "Add your prompt after the flags or attach media."
        ),
    ),
    "ru": _LocaleStrings(
        intro=(
            "Флаги промпта (действуют только на один ход, "
            "ставятся в начале или в конце сообщения):"
        ),
        disabled_notice="(Сейчас плагин отключён: enabled=false)",
        builtins_header="Встроенные флаги:",
        effort_line="- Усилие рассуждения: {efforts} или --effort=<level>",
        notools_line="- Отключить инструменты: --notools",
        model_line="- Смена модели: --model=<id> ({policy})",
        model_disabled="отключён в этом профиле (пресеты с моделью продолжают работать)",
        model_allowlist="разрешены: {allowed}",
        model_any="разрешена любая модель",
        presets_header="Пресеты профиля:",
        presets_none="Пресеты профиля: не настроены",
        examples_header="Примеры:",
        examples=(
            "- --xhigh --notools Объясни этот дифф без запуска инструментов",
            "- \u2014xhigh Сделай краткое ревью (мобильное тире работает так же, как --)",
            "- Подпись к фото или документу: --high Разбери схему на изображении",
        ),
        flag_only_header=(
            "Получены только флаги ({flags}) без текста промпта. "
            "Добавьте сам запрос или прикрепите файл/фото."
        ),
    ),
}


def _strings(locale: str) -> _LocaleStrings:
    return _LOCALES.get(locale, _LOCALES["en"])


def _describe_preset(preset: Preset) -> str:
    ov = preset.override
    parts: list[str] = []
    if ov.model is not None:
        parts.append(f"model={ov.model}")
    if ov.reasoning_effort is not None:
        parts.append(f"effort={ov.reasoning_effort}")
    if ov.tools is False:
        parts.append("no-tools")
    elif ov.tools is True:
        parts.append("tools=on")
    if ov.temperature is not None:
        parts.append(f"temp={ov.temperature:g}")
    if ov.max_tokens is not None:
        parts.append(f"max_tokens={ov.max_tokens}")
    return ", ".join(parts)


def _format_model_policy(settings: PluginSettings, loc: _LocaleStrings) -> str:
    if not settings.allow_model_override:
        return loc.model_disabled
    if settings.allowed_models:
        return loc.model_allowlist.format(allowed=", ".join(settings.allowed_models))
    return loc.model_any


def format_flags_help(settings: PluginSettings) -> str:
    """Format the /flags command output in the configured locale ('en' or 'ru')."""
    loc = _strings(settings.locale)
    effort_list = " ".join(f"--{level}" for level in EFFORT_LEVELS)
    model_status = _format_model_policy(settings, loc)

    lines = [loc.intro]
    if not settings.enabled:
        lines.append(loc.disabled_notice)
    lines.extend(
        [
            "",
            loc.builtins_header,
            loc.effort_line.format(efforts=effort_list),
            loc.notools_line,
            loc.model_line.format(policy=model_status),
            "",
        ]
    )

    if settings.presets:
        lines.append(loc.presets_header)
        for name in sorted(settings.presets):
            preset = settings.presets[name]
            lines.append(f"- --{preset.name} -> {_describe_preset(preset)}")
    else:
        lines.append(loc.presets_none)

    lines.extend(["", loc.examples_header, *loc.examples])
    return "\n".join(lines)


def format_flag_only_reply(matched_flags: tuple[str, ...], settings: PluginSettings) -> str:
    """Format feedback when a user sends only flags without prompt text or media."""
    loc = _strings(settings.locale)
    header = loc.flag_only_header.format(flags=" ".join(matched_flags))
    return f"{header}\n\n{format_flags_help(settings)}"


def format_receipt(override: TurnOverride) -> str:
    """Format a compact single-line turn receipt such as '_⚡ xhigh · no-tools_'."""
    parts: list[str] = []
    if override.model is not None:
        parts.append(override.model)
    if override.reasoning_effort is not None:
        parts.append(override.reasoning_effort)
    if override.tools is False:
        parts.append("no-tools")
    elif override.tools is True:
        parts.append("tools")
    if override.temperature is not None:
        parts.append(f"temp={override.temperature:g}")
    if override.max_tokens is not None:
        parts.append(f"max={override.max_tokens}")
    if not parts:
        return ""
    joined = " \u00b7 ".join(parts)
    return f"_\u26a1 {joined}_"


def append_receipt(response_text: str, override: TurnOverride) -> str:
    """Append a compact single-line receipt to *response_text* without duplicating it."""
    if not response_text or not response_text.strip():
        return response_text
    receipt = format_receipt(override)
    if not receipt:
        return response_text
    stripped = response_text.rstrip()
    if stripped.endswith(receipt):
        return response_text
    return f"{stripped}\n\n{receipt}"
