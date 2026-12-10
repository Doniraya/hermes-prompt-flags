"""Immutable data models and settings loader for hermes-prompt-flags."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("hermes.plugins.hermes-prompt-flags")

EFFORT_LEVELS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

BUILTIN_FLAG_NAMES: frozenset[str] = frozenset({*EFFORT_LEVELS, "effort", "notools", "model"})
SUPPORTED_LOCALES: frozenset[str] = frozenset({"en", "ru"})
DEFAULT_PENDING_TTL_SECONDS: float = 120.0


@dataclass(frozen=True)
class TurnOverride:
    """One-shot per-turn overrides parsed from prompt flags or presets."""

    reasoning_effort: str | None = None
    model: str | None = None
    tools: bool | None = None
    temperature: float | None = None
    max_tokens: int | None = None

    @property
    def is_empty(self) -> bool:
        """Return True when no override field is set."""
        return (
            self.reasoning_effort is None
            and self.model is None
            and self.tools is None
            and self.temperature is None
            and self.max_tokens is None
        )

    def merged_with(self, other: TurnOverride) -> TurnOverride:
        """Return a new TurnOverride where non-None fields in *other* win."""
        return TurnOverride(
            reasoning_effort=(
                other.reasoning_effort
                if other.reasoning_effort is not None
                else self.reasoning_effort
            ),
            model=other.model if other.model is not None else self.model,
            tools=other.tools if other.tools is not None else self.tools,
            temperature=(
                other.temperature if other.temperature is not None else self.temperature
            ),
            max_tokens=other.max_tokens if other.max_tokens is not None else self.max_tokens,
        )


@dataclass(frozen=True)
class Preset:
    """Named user-configured shortcut expanding into a TurnOverride."""

    name: str
    reasoning_effort: str | None = None
    model: str | None = None
    tools: bool | None = None
    temperature: float | None = None
    max_tokens: int | None = None

    def to_override(self) -> TurnOverride:
        """Convert this preset into a TurnOverride."""
        return TurnOverride(
            reasoning_effort=self.reasoning_effort,
            model=self.model,
            tools=self.tools,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )


@dataclass(frozen=True)
class ParseResult:
    """Output of parsing prompt flags from a message."""

    cleaned_text: str
    override: TurnOverride
    matched_flags: tuple[str, ...] = ()
    flag_only: bool = False


def _parse_bool(raw: Any, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    return default


def _parse_float(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.strip())
        except ValueError:
            return None
    return None


def _parse_int(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        try:
            return int(raw.strip())
        except ValueError:
            return None
    return None


def _parse_presets(raw_presets: Any) -> dict[str, Preset]:
    if not isinstance(raw_presets, Mapping):
        return {}

    parsed: dict[str, Preset] = {}
    for raw_name, raw_spec in raw_presets.items():
        if not isinstance(raw_name, str) or not isinstance(raw_spec, Mapping):
            continue
        name = raw_name.strip().lower()
        if not name:
            continue
        if name in BUILTIN_FLAG_NAMES:
            logger.warning(
                "Preset name %r conflicts with a built-in flag and will be ignored",
                raw_name,
            )
            continue

        raw_effort = raw_spec.get("reasoning_effort")
        effort: str | None = None
        if isinstance(raw_effort, str) and raw_effort.strip().lower() in EFFORT_LEVELS:
            effort = raw_effort.strip().lower()
        elif raw_effort is not None:
            logger.warning(
                "Preset %r has invalid reasoning_effort %r; ignoring field",
                name,
                raw_effort,
            )

        raw_model = raw_spec.get("model")
        model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None

        raw_tools = raw_spec.get("tools")
        tools = raw_tools if isinstance(raw_tools, bool) else None

        temperature = _parse_float(raw_spec.get("temperature"))
        max_tokens = _parse_int(raw_spec.get("max_tokens"))
        if max_tokens is not None and max_tokens <= 0:
            max_tokens = None

        preset = Preset(
            name=name,
            reasoning_effort=effort,
            model=model,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not preset.to_override().is_empty:
            parsed[name] = preset
    return parsed


@dataclass(frozen=True)
class PluginSettings:
    """Validated plugin configuration for a single Hermes profile."""

    enabled: bool = True
    allow_model_override: bool = True
    allowed_models: tuple[str, ...] = ()
    presets: Mapping[str, Preset] = field(default_factory=dict)
    show_receipt: bool = False
    locale: str = "en"
    pending_ttl_seconds: float = DEFAULT_PENDING_TTL_SECONDS

    @classmethod
    def from_config(cls, getter: Callable[[str, Any], Any]) -> PluginSettings:
        """Build validated settings from a PluginContext.get_config-style getter."""

        def _read(key: str, default: Any) -> Any:
            try:
                value = getter(key, default)
            except Exception:
                return default
            return default if value is None else value

        enabled = _parse_bool(_read("enabled", True), True)
        allow_model_override = _parse_bool(_read("allow_model_override", True), True)

        raw_allowed = _read("allowed_models", [])
        allowed_models: tuple[str, ...] = ()
        if isinstance(raw_allowed, (list, tuple)):
            allowed_models = tuple(
                item.strip() for item in raw_allowed if isinstance(item, str) and item.strip()
            )

        presets = _parse_presets(_read("presets", {}))
        show_receipt = _parse_bool(_read("show_receipt", False), False)

        raw_locale = _read("locale", "en")
        locale = (
            raw_locale.strip().lower()
            if isinstance(raw_locale, str) and raw_locale.strip().lower() in SUPPORTED_LOCALES
            else "en"
        )

        raw_ttl = _parse_float(_read("pending_ttl_seconds", DEFAULT_PENDING_TTL_SECONDS))
        ttl = raw_ttl if raw_ttl is not None and raw_ttl > 0 else DEFAULT_PENDING_TTL_SECONDS

        return cls(
            enabled=enabled,
            allow_model_override=allow_model_override,
            allowed_models=allowed_models,
            presets=presets,
            show_receipt=show_receipt,
            locale=locale,
            pending_ttl_seconds=ttl,
        )

    def is_adhoc_model_allowed(self, model_id: str) -> bool:
        """Check whether an ad-hoc --model=<id> flag is permitted by settings."""
        if not self.allow_model_override:
            return False
        if not self.allowed_models:
            return True
        return model_id in self.allowed_models
