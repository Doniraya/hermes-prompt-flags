"""Localized /flags help, flag-only feedback, and turn receipt formatters."""

from __future__ import annotations

from .models import EFFORT_LEVELS, PluginSettings, Preset, TurnOverride


def _describe_preset(preset: Preset) -> str:
    parts: list[str] = []
    if preset.model is not None:
        parts.append(f"model={preset.model}")
    if preset.reasoning_effort is not None:
        parts.append(f"effort={preset.reasoning_effort}")
    if preset.tools is False:
        parts.append("no-tools")
    elif preset.tools is True:
        parts.append("tools=on")
    if preset.temperature is not None:
        parts.append(f"temp={preset.temperature:g}")
    if preset.max_tokens is not None:
        parts.append(f"max_tokens={preset.max_tokens}")
    return ", ".join(parts)


def _format_model_policy(settings: PluginSettings) -> str:
    is_ru = settings.locale == "ru"
    if not settings.allow_model_override:
        return (
            "отключён в этом профиле (пресеты с моделью продолжают работать)"
            if is_ru
            else "disabled in this profile (presets with a model still work)"
        )
    if settings.allowed_models:
        allowed = ", ".join(settings.allowed_models)
        return f"разрешены: {allowed}" if is_ru else f"allowlist: {allowed}"
    return "разрешена любая модель" if is_ru else "enabled (any model)"


def format_flags_help(settings: PluginSettings) -> str:
    """Format the /flags command output in the configured locale ('en' or 'ru')."""
    effort_list = " ".join(f"--{level}" for level in EFFORT_LEVELS)
    model_status = _format_model_policy(settings)
    is_ru = settings.locale == "ru"

    if is_ru:
        lines = [
            (
                "Флаги промпта (действуют только на один ход, "
                "ставятся в начале или в конце сообщения):"
            ),
            "",
            "Встроенные флаги:",
            f"- Усилие рассуждения: {effort_list} или --effort=<level>",
            "- Отключить инструменты: --notools",
            f"- Смена модели: --model=<id> ({model_status})",
        ]
        if not settings.enabled:
            lines.insert(1, "(Сейчас плагин отключён: enabled=false)")
    else:
        lines = [
            "Prompt flags (one-shot per turn, placed at the start or end of a message):",
            "",
            "Built-in flags:",
            f"- Reasoning effort: {effort_list} or --effort=<level>",
            "- Disable tools: --notools",
            f"- Model override: --model=<id> ({model_status})",
        ]
        if not settings.enabled:
            lines.insert(1, "(Plugin is currently disabled: enabled=false)")

    lines.append("")
    if settings.presets:
        lines.append("Пресеты профиля:" if is_ru else "Active presets:")
        for name in sorted(settings.presets):
            preset = settings.presets[name]
            lines.append(f"- --{preset.name} -> {_describe_preset(preset)}")
    else:
        lines.append(
            "Пресеты профиля: не настроены" if is_ru else "Active presets: none configured"
        )

    lines.append("")
    if is_ru:
        lines.extend(
            [
                "Примеры:",
                "- --xhigh --notools Объясни этот дифф без запуска инструментов",
                "- \u2014xhigh Сделай краткое ревью (мобильное тире работает так же, как --)",
                "- Подпись к фото или документу: --high Разбери схему на изображении",
            ]
        )
    else:
        lines.extend(
            [
                "Examples:",
                "- --xhigh --notools Explain this diff without running tools",
                "- \u2014xhigh Quick review (mobile em-dash works the same as --)",
                "- Photo or document caption: --high Inspect the diagram in this image",
            ]
        )

    return "\n".join(lines)


def format_flag_only_reply(matched_flags: tuple[str, ...], settings: PluginSettings) -> str:
    """Format feedback when a user sends only flags without prompt text or media."""
    flags_str = " ".join(matched_flags)
    if settings.locale == "ru":
        header = (
            f"Получены только флаги ({flags_str}) без текста промпта. "
            "Добавьте сам запрос или прикрепите файл/фото."
        )
    else:
        header = (
            f"Received flags only ({flags_str}) with no prompt text. "
            "Add your prompt after the flags or attach media."
        )
    return f"{header}\n\n{format_flags_help(settings)}"


def format_receipt(override: TurnOverride, settings: PluginSettings) -> str:
    """Format a compact single-line turn receipt such as '_⚡ xhigh · no-tools_'."""
    del settings  # Reserved for future locale-specific labels; receipt stays compact.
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


def append_receipt(response_text: str, override: TurnOverride, settings: PluginSettings) -> str:
    """Append a compact single-line receipt to *response_text* without duplicating it."""
    if not response_text or not response_text.strip():
        return response_text
    receipt = format_receipt(override, settings)
    if not receipt:
        return response_text
    stripped = response_text.rstrip()
    if stripped.endswith(receipt):
        return response_text
    return f"{stripped}\n\n{receipt}"
