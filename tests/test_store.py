"""Tests for the thread-safe TurnOverrideStore seam (Q4, Q5, Q11)."""

from __future__ import annotations

from hermes_prompt_flags.models import TurnOverride
from hermes_prompt_flags.store import SourceIdentity, TurnOverrideStore


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_pending_override_requires_admission_to_block_unauthorized_senders() -> None:
    clock = FakeClock()
    store = TurnOverrideStore(clock=clock)

    attacker = SourceIdentity(platform="telegram", chat_id="-1001", thread_id="", user_id="bad")
    owner = SourceIdentity(platform="telegram", chat_id="-1001", thread_id="", user_id="good")

    store.record_pending(
        source=attacker,
        override=TurnOverride(reasoning_effort="xhigh", model="expensive-model"),
        cleaned_text="hello",
        has_media=False,
        message_id="msg-attacker",
        session_id="sess-group",
        ttl_seconds=120.0,
    )

    store.confirm_admission(
        source=owner,
        message_id="msg-owner",
        text="hello",
    )

    consumed = store.consume_pending(
        session_id="sess-group",
        platform="telegram",
        user_text="hello",
        has_media=False,
    )
    assert consumed is None


def test_admitted_pending_override_binds_to_session_and_consumes_once() -> None:
    clock = FakeClock()
    store = TurnOverrideStore(clock=clock)
    owner = SourceIdentity(platform="telegram", chat_id="123", thread_id="", user_id="42")
    override = TurnOverride(reasoning_effort="xhigh", tools=False)

    store.record_pending(
        source=owner,
        override=override,
        cleaned_text="Explain this",
        has_media=False,
        message_id="m-1",
        session_id="",
        ttl_seconds=60.0,
    )
    admitted = store.confirm_admission(
        source=owner,
        message_id="m-1",
        text="Explain this",
    )
    assert admitted is True

    first = store.consume_pending(
        session_id="sess-new-1",
        platform="telegram",
        user_text="Explain this",
        has_media=False,
    )
    assert first == override

    second = store.consume_pending(
        session_id="sess-new-1",
        platform="telegram",
        user_text="Explain this",
        has_media=False,
    )
    assert second is None


def test_shared_group_admission_without_source_user_id_matches_by_message_id() -> None:
    store = TurnOverrideStore()
    event_src = SourceIdentity(platform="telegram", chat_id="-100", thread_id="5", user_id="42")
    admitted_src = SourceIdentity(platform="telegram", chat_id="-100", thread_id="5", user_id="")
    override = TurnOverride(reasoning_effort="high")

    store.record_pending(
        source=event_src,
        override=override,
        cleaned_text="Check logs",
        has_media=False,
        message_id="grp-msg-99",
        session_id="sess-grp",
        ttl_seconds=60.0,
    )
    assert store.confirm_admission(source=admitted_src, message_id="grp-msg-99", text="Check logs")

    consumed = store.consume_pending(
        session_id="sess-grp",
        platform="telegram",
        user_text="Check logs",
        has_media=False,
    )
    assert consumed == override


def test_pending_override_expires_after_ttl() -> None:
    clock = FakeClock()
    store = TurnOverrideStore(clock=clock)
    src = SourceIdentity(platform="telegram", chat_id="123", thread_id="", user_id="42")

    store.record_pending(
        source=src,
        override=TurnOverride(reasoning_effort="high"),
        cleaned_text="Analyze",
        has_media=False,
        message_id="m-ttl",
        session_id="sess-1",
        ttl_seconds=30.0,
    )
    store.confirm_admission(source=src, message_id="m-ttl", text="Analyze")

    clock.advance(31.0)
    assert (
        store.consume_pending(
            session_id="sess-1",
            platform="telegram",
            user_text="Analyze",
            has_media=False,
        )
        is None
    )


def test_active_turn_persists_across_tool_loop_and_resets_on_next_turn() -> None:
    store = TurnOverrideStore()
    override = TurnOverride(reasoning_effort="xhigh", model="claude-opus-4-7")

    store.activate_turn("sess-1", "turn-A", override)
    assert store.get_active_turn("sess-1", "turn-A") == override
    assert store.get_active_turn("sess-1", "turn-A") == override
    assert store.get_active_turn("sess-1", "turn-B") is None
    assert store.get_active_turn("sess-2", "turn-A") is None

    assert store.pop_receipt_override("sess-1", "turn-A") == override
    assert store.pop_receipt_override("sess-1", "turn-A") is None


def test_media_caption_pending_matches_multimodal_turn_but_not_unrelated_text_turn() -> None:
    store = TurnOverrideStore()
    src = SourceIdentity(platform="telegram", chat_id="55", thread_id="9", user_id="7")
    override = TurnOverride(reasoning_effort="high")

    store.record_pending(
        source=src,
        override=override,
        cleaned_text="",
        has_media=True,
        message_id="photo-1",
        session_id="",
        ttl_seconds=60.0,
    )
    assert store.confirm_admission(source=src, message_id="photo-1", text="")

    # Unrelated plain-text turn on the same platform must NOT steal the media-only override.
    assert (
        store.consume_pending(
            session_id="sess-other",
            platform="telegram",
            user_text="Regular text question",
            has_media=False,
        )
        is None
    )

    consumed = store.consume_pending(
        session_id="sess-photo",
        platform="telegram",
        user_text="",
        has_media=True,
    )
    assert consumed == override


def test_session_scoped_media_caption_pending_matches_text_wrapped_document() -> None:
    store = TurnOverrideStore()
    src = SourceIdentity(platform="telegram", chat_id="55", thread_id="", user_id="7")
    override = TurnOverride(reasoning_effort="xhigh")

    store.record_pending(
        source=src,
        override=override,
        cleaned_text="",
        has_media=True,
        message_id="doc-1",
        session_id="sess-doc",
        ttl_seconds=60.0,
    )
    assert store.confirm_admission(source=src, message_id="doc-1", text="")

    # Different session cannot steal the override even with text-wrapped content.
    assert (
        store.consume_pending(
            session_id="sess-other",
            platform="telegram",
            user_text="[Attached file: report.pdf]",
            has_media=False,
        )
        is None
    )

    # Exact session_id matches the text-wrapped document prompt when has_media is False.
    consumed = store.consume_pending(
        session_id="sess-doc",
        platform="telegram",
        user_text="[Attached file: report.pdf]",
        has_media=False,
    )
    assert consumed == override
