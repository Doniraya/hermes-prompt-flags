"""Thread-safe per-turn override state store with TTL and admission isolation."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .models import TurnOverride

_MAX_PENDING = 256
_MAX_ACTIVE_TURNS = 256
_MAX_RECEIPTS = 256


@dataclass(frozen=True)
class SourceIdentity:
    """Normalized gateway sender identity used to isolate pre-auth pending overrides."""

    platform: str
    chat_id: str
    thread_id: str
    user_id: str


@dataclass
class _PendingEntry:
    source: SourceIdentity
    override: TurnOverride
    cleaned_text: str
    has_media: bool
    message_id: str
    session_id: str
    expires_at: float
    admitted: bool = False
    session_key: str = ""


class TurnOverrideStore:
    """Thread-safe store bridging gateway ingress hooks, llm_request, and output receipts."""

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._pending: list[_PendingEntry] = []
        self._active_turns: dict[tuple[str, str], TurnOverride] = {}
        self._receipts: dict[tuple[str, str], TurnOverride] = {}

    def _prune_locked(self, now: float) -> None:
        self._pending = [entry for entry in self._pending if entry.expires_at > now]
        if len(self._pending) > _MAX_PENDING:
            self._pending = self._pending[-_MAX_PENDING:]
        if len(self._active_turns) > _MAX_ACTIVE_TURNS:
            excess = len(self._active_turns) - _MAX_ACTIVE_TURNS
            for key in list(self._active_turns)[:excess]:
                self._active_turns.pop(key, None)
        if len(self._receipts) > _MAX_RECEIPTS:
            excess = len(self._receipts) - _MAX_RECEIPTS
            for key in list(self._receipts)[:excess]:
                self._receipts.pop(key, None)

    def record_pending(
        self,
        *,
        source: SourceIdentity,
        override: TurnOverride,
        cleaned_text: str,
        has_media: bool,
        message_id: str,
        session_id: str,
        ttl_seconds: float,
    ) -> None:
        """Record an unadmitted pre-auth gateway override isolated by *source*."""
        if override.is_empty:
            return
        now = self._clock()
        entry = _PendingEntry(
            source=source,
            override=override,
            cleaned_text=cleaned_text.strip(),
            has_media=has_media,
            message_id=message_id,
            session_id=session_id,
            expires_at=now + max(ttl_seconds, 1.0),
        )
        with self._lock:
            self._prune_locked(now)
            # Replace an older unadmitted entry with the same source and message_id if retried.
            if message_id:
                self._pending = [
                    existing
                    for existing in self._pending
                    if not (existing.source == source and existing.message_id == message_id)
                ]
            self._pending.append(entry)

    def confirm_admission(
        self,
        *,
        source: SourceIdentity,
        session_key: str,
        message_id: str,
        text: str,
    ) -> bool:
        """Mark a matching pre-auth pending override as authorized after gateway admission."""
        now = self._clock()
        norm_text = text.strip()
        with self._lock:
            self._prune_locked(now)
            # Priority 1: exact source + non-empty message_id match.
            if message_id:
                for entry in reversed(self._pending):
                    if (
                        not entry.admitted
                        and entry.source == source
                        and entry.message_id == message_id
                    ):
                        entry.admitted = True
                        entry.session_key = session_key
                        return True
            # Priority 2: exact source + cleaned text match (when platform omits message_id).
            for entry in reversed(self._pending):
                if (
                    not entry.admitted
                    and entry.source == source
                    and entry.cleaned_text == norm_text
                ):
                    entry.admitted = True
                    entry.session_key = session_key
                    return True
            return False

    def consume_pending(
        self,
        *,
        session_id: str,
        platform: str,
        user_text: str,
        has_media: bool,
    ) -> TurnOverride | None:
        """Atomically pop one admitted pending override matching the starting LLM turn."""
        now = self._clock()
        norm_platform = platform.strip().lower()
        norm_text = user_text.strip()

        with self._lock:
            self._prune_locked(now)

            # Priority 1: exact session_id match on an admitted entry.
            if session_id:
                for idx, entry in enumerate(self._pending):
                    if entry.admitted and entry.session_id and entry.session_id == session_id:
                        return self._pending.pop(idx).override

            # Priority 2: brand-new session (no session_id yet at pre_gateway_dispatch time),
            # matched strictly among admitted entries on the same platform.
            admitted_same_platform = [
                (idx, entry)
                for idx, entry in enumerate(self._pending)
                if entry.admitted
                and not entry.session_id
                and (not norm_platform or entry.source.platform == norm_platform)
            ]

            # 2a: exact cleaned text match
            if norm_text:
                for idx, entry in admitted_same_platform:
                    if entry.cleaned_text and entry.cleaned_text == norm_text:
                        return self._pending.pop(idx).override
                # 2b: gateway wrapped the prompt with reply/sender context
                for idx, entry in admitted_same_platform:
                    if entry.cleaned_text and entry.cleaned_text in norm_text:
                        return self._pending.pop(idx).override

            # 2c: media attachment whose caption was flag-only (cleaned_text == "")
            for idx, entry in admitted_same_platform:
                if entry.has_media and not entry.cleaned_text and (has_media or bool(norm_text)):
                    return self._pending.pop(idx).override

            return None

    def activate_turn(self, session_id: str, turn_id: str, override: TurnOverride) -> None:
        """Pin *override* to (session_id, turn_id) for all tool-loop API calls in this turn."""
        if override.is_empty:
            return
        key = (session_id, turn_id)
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            self._active_turns[key] = override
            self._receipts[key] = override

    def get_active_turn(self, session_id: str, turn_id: str) -> TurnOverride | None:
        """Return the active override for (session_id, turn_id), or None."""
        with self._lock:
            return self._active_turns.get((session_id, turn_id))

    def pop_receipt_override(self, session_id: str, turn_id: str) -> TurnOverride | None:
        """Pop the override for receipt rendering once per (session_id, turn_id)."""
        with self._lock:
            return self._receipts.pop((session_id, turn_id), None)
