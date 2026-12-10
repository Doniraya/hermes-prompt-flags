"""Hermes Agent plugin entry point wiring hooks, llm_request middleware, and /flags."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from .formatting import append_receipt, format_flag_only_reply, format_flags_help, format_receipt
from .models import PluginSettings
from .parser import (
    extract_last_user_snapshot,
    parse_prompt_flags,
    strip_flags_from_last_user_message,
)
from .store import SourceIdentity, TurnOverrideStore
from .wire import apply_override_to_request

PLUGIN_ID = "hermes-prompt-flags"

logger = logging.getLogger("hermes.plugins.hermes-prompt-flags")


def _platform_str(raw: Any) -> str:
    if raw is None:
        return ""
    value = getattr(raw, "value", raw)
    return str(value).strip().lower()


def _source_from_event(event: Any) -> SourceIdentity:
    source = getattr(event, "source", None)
    platform = _platform_str(getattr(source, "platform", None))
    chat_id = str(getattr(source, "chat_id", None) or "")
    thread_id = str(getattr(source, "thread_id", None) or "")
    event_user = getattr(event, "user_id", None)
    source_user = getattr(source, "user_id", None)
    user_id = str(event_user if event_user is not None else (source_user or ""))
    return SourceIdentity(
        platform=platform,
        chat_id=chat_id,
        thread_id=thread_id,
        user_id=user_id,
    )


def _source_from_dict(platform: str, raw_source: Any) -> SourceIdentity:
    if isinstance(raw_source, Mapping):
        plat = _platform_str(raw_source.get("platform") or platform)
        return SourceIdentity(
            platform=plat,
            chat_id=str(raw_source.get("chat_id") or ""),
            thread_id=str(raw_source.get("thread_id") or ""),
            user_id=str(raw_source.get("user_id") or ""),
        )
    return SourceIdentity(
        platform=_platform_str(platform),
        chat_id="",
        thread_id="",
        user_id="",
    )


def _has_event_media(event: Any) -> bool:
    media_urls = getattr(event, "media_urls", None)
    return isinstance(media_urls, (list, tuple)) and len(media_urls) > 0


def _try_resolve_session_id(
    event: Any, session_store: Any, extra: Mapping[str, Any] | None = None
) -> str:
    """Best-effort session_id lookup from hook arguments without private Hermes core imports."""
    if extra:
        direct_sid = extra.get("session_id")
        if isinstance(direct_sid, str) and direct_sid:
            return direct_sid

    source = getattr(event, "source", None)
    for holder in (event, source):
        sid = getattr(holder, "session_id", None)
        if isinstance(sid, str) and sid:
            return sid

    if session_store is None:
        return ""
    peek = getattr(session_store, "peek_session_id", None)
    if not callable(peek):
        return ""

    candidate_keys: list[Any] = [
        extra.get("session_key") if extra else None,
        getattr(event, "session_key", None),
        getattr(source, "session_key", None),
    ]
    for session_key in candidate_keys:
        if isinstance(session_key, str) and session_key:
            try:
                sid = peek(session_key)
                if isinstance(sid, str) and sid:
                    return sid
            except Exception:
                pass
    return ""


class PromptFlagsPlugin:
    """Stateful coordinator binding settings, turn store, parser, and wire adapter."""

    def __init__(self, ctx: Any, store: TurnOverrideStore | None = None) -> None:
        self._ctx = ctx
        self._store = store or TurnOverrideStore()

    def _load_settings(self) -> PluginSettings:
        getter = getattr(self._ctx, "get_config", None)
        if callable(getter):
            return PluginSettings.from_config(getter)
        return PluginSettings()

    def on_pre_gateway_dispatch(
        self,
        *,
        event: Any = None,
        session_store: Any = None,
        **_extra: Any,
    ) -> dict[str, Any] | None:
        """Strip recognized prompt flags at gateway ingress and stage a pre-auth override."""
        try:
            settings = self._load_settings()
            if not settings.enabled or event is None:
                return None

            raw_text = getattr(event, "text", None)
            if not isinstance(raw_text, str) or not raw_text:
                return None

            parsed = parse_prompt_flags(raw_text, settings)
            if parsed.override.is_empty:
                return None

            has_media = _has_event_media(event)
            # Flag-only text without media is deferred to post_gateway_admission so
            # Hermes runs user authorization first and can send a clean help reply.
            if parsed.flag_only and not has_media:
                return None

            source = _source_from_event(event)
            message_id = str(getattr(event, "message_id", None) or "")
            session_id = _try_resolve_session_id(event, session_store, _extra)

            self._store.record_pending(
                source=source,
                override=parsed.override,
                cleaned_text=parsed.cleaned_text,
                has_media=has_media,
                message_id=message_id,
                session_id=session_id,
                ttl_seconds=settings.pending_ttl_seconds,
            )
            return {"action": "rewrite", "text": parsed.cleaned_text}
        except Exception:
            logger.debug("hermes-prompt-flags: pre_gateway_dispatch failed", exc_info=True)
            return None

    def on_post_gateway_admission(
        self,
        *,
        session_key: str = "",
        platform: str = "",
        source: Any = None,
        message_id: Any = None,
        text: str = "",
        **_extra: Any,
    ) -> dict[str, Any] | None:
        """Confirm authorized pending overrides and reply cleanly to flag-only messages."""
        del session_key
        try:
            settings = self._load_settings()
            if not settings.enabled:
                return None

            src = _source_from_dict(platform, source)
            msg_id = str(message_id or "")
            safe_text = text if isinstance(text, str) else ""

            admitted = self._store.confirm_admission(
                source=src,
                message_id=msg_id,
                text=safe_text,
            )
            if admitted:
                return None

            if safe_text:
                parsed = parse_prompt_flags(safe_text, settings)
                if parsed.flag_only and (parsed.matched_flags or parsed.ignored_flags):
                    all_flags = parsed.matched_flags or parsed.ignored_flags
                    reply = format_flag_only_reply(all_flags, settings)
                    return {"action": "handled", "reply": reply}
            return None
        except Exception:
            logger.debug("hermes-prompt-flags: post_gateway_admission failed", exc_info=True)
            return None

    def on_llm_request(
        self,
        *,
        request: dict[str, Any],
        session_id: str = "",
        turn_id: str = "",
        platform: str = "",
        model: str = "",
        api_mode: str = "",
        api_call_count: int = 1,
        **_extra: Any,
    ) -> dict[str, Any] | None:
        """Apply active per-turn overrides across every API call of the same turn_id."""
        del api_call_count
        try:
            settings = self._load_settings()
            if not settings.enabled or not isinstance(request, dict):
                return None

            sid = str(session_id or "")
            tid = str(turn_id or "")

            override = self._store.get_active_turn(sid, tid) if tid else None
            working_request = request
            stripped_in_middleware = False

            if override is None:
                user_text, has_media = extract_last_user_snapshot(request)
                override = self._store.consume_pending(
                    session_id=sid,
                    platform=str(platform or ""),
                    user_text=user_text,
                    has_media=has_media,
                )
                if override is None:
                    working_request, parsed = strip_flags_from_last_user_message(request, settings)
                    if parsed is not None and not parsed.override.is_empty:
                        override = parsed.override
                        stripped_in_middleware = True

                if override is not None and not override.is_empty and tid:
                    self._store.activate_turn(sid, tid, override)
            else:
                # On tool-loop calls 2+ of a fallback-parsed turn, Hermes replays the
                # original unstripped user message from memory; strip it on every call.
                working_request, parsed = strip_flags_from_last_user_message(request, settings)
                if parsed is not None:
                    stripped_in_middleware = True

            if override is None or override.is_empty:
                return None

            updated_request, changed = apply_override_to_request(
                working_request,
                override,
                api_mode=str(api_mode or ""),
                model=str(model or ""),
            )
            if not changed and not stripped_in_middleware:
                return None

            reason = format_receipt(override).strip("_") or "prompt flags applied"
            return {
                "request": updated_request,
                "source": PLUGIN_ID,
                "reason": reason,
            }
        except Exception:
            logger.debug("hermes-prompt-flags: llm_request middleware failed", exc_info=True)
            return None

    def on_pre_tool_call(
        self,
        *,
        tool_name: str = "",
        session_id: str = "",
        turn_id: str = "",
        **_extra: Any,
    ) -> dict[str, str] | None:
        """Defense-in-depth: block tool calls on --notools turns if a proxy ignores tool_choice."""
        try:
            settings = self._load_settings()
            if not settings.enabled:
                return None

            sid = str(session_id or "")
            tid = str(turn_id or "")
            if not tid:
                return None

            override = self._store.get_active_turn(sid, tid)
            if override is None or override.tools is not False:
                return None

            name = str(tool_name or "")
            return {
                "action": "block",
                "message": (
                    f"Tool '{name}' is disabled for this turn (--notools). "
                    "Answer the user directly without calling tools."
                ),
            }
        except Exception:
            logger.debug("hermes-prompt-flags: pre_tool_call failed", exc_info=True)
            return None

    def on_transform_llm_output(
        self,
        *,
        response_text: str = "",
        session_id: str = "",
        turn_id: str = "",
        **_extra: Any,
    ) -> str | None:
        """Optionally append a compact one-line receipt when show_receipt is enabled."""
        try:
            settings = self._load_settings()
            if not settings.enabled or not settings.show_receipt:
                return None
            if not isinstance(response_text, str) or not response_text.strip():
                return None

            sid = str(session_id or "")
            tid = str(turn_id or "")
            if not tid:
                return None

            override = self._store.pop_receipt_override(sid, tid)
            if override is None or override.is_empty:
                return None

            updated = append_receipt(response_text, override)
            return updated if updated != response_text else None
        except Exception:
            logger.debug("hermes-prompt-flags: transform_llm_output failed", exc_info=True)
            return None

    def on_flags_command(self, raw_args: str = "", **_extra: Any) -> str:
        """Handle the /flags slash command."""
        del raw_args
        return format_flags_help(self._load_settings())


def register(ctx: Any) -> None:
    """Register hermes-prompt-flags hooks, middleware, and /flags command with Hermes."""
    plugin = PromptFlagsPlugin(ctx)
    ctx.register_hook("pre_gateway_dispatch", plugin.on_pre_gateway_dispatch)
    ctx.register_hook("post_gateway_admission", plugin.on_post_gateway_admission)
    ctx.register_hook("pre_tool_call", plugin.on_pre_tool_call)
    ctx.register_hook("transform_llm_output", plugin.on_transform_llm_output)
    ctx.register_middleware("llm_request", plugin.on_llm_request)
    ctx.register_command(
        "flags",
        plugin.on_flags_command,
        description="Show available per-message prompt flags, model policy, and profile presets",
        argument_mode="text",
    )
    logger.info("hermes-prompt-flags registered")
