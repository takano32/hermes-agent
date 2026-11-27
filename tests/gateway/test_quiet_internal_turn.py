"""A self-injected turn whose message starts with ``[hermes:quiet]`` runs without being presented.

zerozari00's mcp-ask injects an MCP request as the next turn of a conversation and copies the request and
the answer to its admin channel. When the conversation IS that channel, the reply would sit next to its
own copy, so mcp-ask marks the turn quiet: the turn runs and post_llm_call sees the answer, nothing is
posted. Human content never mutes, and an injected turn without the line is delivered as before.
"""
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.response_filters import INTERNAL_NOTIFICATION_DISPLAY_KIND
from gateway.session import SessionSource
from gateway.warning_notifications import (
    QUIET_TURN_LINE, diagnostic_wake_muted, quiet_internal_turn, quiet_turn_text,
)

QUIET = f"{QUIET_TURN_LINE}\n[MCP 経由の依頼 id=abc]\nhello"
PLAIN = "[MCP 経由の依頼 id=abc]\nhello"


def test_only_an_internal_turn_whose_first_line_is_the_marker_is_quiet():
    assert quiet_internal_turn(INTERNAL_NOTIFICATION_DISPLAY_KIND, QUIET)
    assert quiet_internal_turn(INTERNAL_NOTIFICATION_DISPLAY_KIND, f"  {QUIET_TURN_LINE}  \nx")
    # an ordinary plugin injection, a heartbeat or any other internal turn
    assert not quiet_internal_turn(INTERNAL_NOTIFICATION_DISPLAY_KIND, PLAIN)
    # a person who types the marker: human turns persist with no display kind
    assert not quiet_internal_turn(None, QUIET)
    assert not quiet_internal_turn("process_complete", QUIET)
    # the marker anywhere but the first line
    assert not quiet_internal_turn(INTERNAL_NOTIFICATION_DISPLAY_KIND, f"hello\n{QUIET_TURN_LINE}")
    assert not quiet_internal_turn(INTERNAL_NOTIFICATION_DISPLAY_KIND, None)
    assert not quiet_turn_text(f"{QUIET_TURN_LINE}x\nhello")


def _event(text, internal):
    return MessageEvent(text=text, source=SessionSource(platform=Platform.DISCORD, chat_id="1561300452086390814"),
                        internal=internal)


def test_wake_muted_follows_the_marker_on_internal_events_only():
    assert diagnostic_wake_muted(_event(QUIET, internal=True))
    assert not diagnostic_wake_muted(_event(PLAIN, internal=True))
    assert not diagnostic_wake_muted(_event(QUIET, internal=False))
    event = _event(QUIET, internal=True)
    event._notification_reply_muted = False     # the turn's own snapshot wins
    assert not diagnostic_wake_muted(event)


class Adapter(BasePlatformAdapter):
    async def connect(self, **kwargs):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {"name": "fixture", "type": "group"}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)
        return SendResult(success=True, message_id="sent")


def _adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = Adapter(PlatformConfig(enabled=True), Platform.DISCORD)
    adapter.sent = []
    adapter._start_typing_refresh = lambda *a: None
    adapter._stop_typing_refresh = AsyncMock()
    adapter._run_processing_hook = AsyncMock()
    adapter._fire_post_delivery_callback = AsyncMock()
    adapter._flush_text_debounce_now = AsyncMock()
    adapter._finish_session_task = lambda *a: None
    adapter.send_final_ledgered = AsyncMock(return_value=(SendResult(success=True), adapter))
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("text,internal,delivered", [
    (QUIET, True, False),    # the quiet MCP turn: runs, nothing posted
    (PLAIN, True, True),     # an MCP turn into another chat: posted as before
    (QUIET, False, True),    # a person typing the marker: posted as before
    ("ordinary chat", False, True),
])
async def test_final_reply_and_error_notice(tmp_path, monkeypatch, text, internal, delivered):
    adapter = _adapter(tmp_path, monkeypatch)
    event = _event(text, internal)
    adapter._message_handler = AsyncMock(return_value="the answer")
    await adapter._process_message_background(event, "session")
    assert adapter._message_handler.await_count == 1           # the turn ran either way
    assert adapter.send_final_ledgered.await_count == (1 if delivered else 0)
    adapter._message_handler = AsyncMock(side_effect=RuntimeError("provider detail"))
    await adapter._process_message_background(_event(text, internal), "session")
    assert bool(adapter.sent) is delivered                     # the failure notice too


def _build(message, display_kind, persisted=None):
    """GatewayRunner._run_agent_build_turn_context with only what it touches."""
    from gateway.run import GatewayRunner
    runner = NS(_voice_ack_guild_for=lambda source: None, _delivery_adapter_for=lambda source: None,
                _run_still_current_fn=lambda *a: (lambda: True), _DISPLAY_TO_TURN_CTX=GatewayRunner._DISPLAY_TO_TURN_CTX)
    disp = NS(**{name: None for name in GatewayRunner._DISPLAY_TO_TURN_CTX})
    disp.resolve_display_setting = lambda *a: False
    disp.user_config = {}
    disp.platform_key = "discord"
    disp.needs_progress_queue = False
    source = SessionSource(platform=Platform.DISCORD, chat_id="1561300452086390814")
    ctx, _, _ = GatewayRunner._run_agent_build_turn_context(
        runner, disp, None, message=message, source=source, session_key="sk", run_generation=1,
        persist_user_display_kind=display_kind, persist_user_message=persisted)
    return ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("message,display_kind,muted", [
    (QUIET, INTERNAL_NOTIFICATION_DISPLAY_KIND, True),
    (PLAIN, INTERNAL_NOTIFICATION_DISPLAY_KIND, False),
    (QUIET, None, False),
    ("ordinary chat", None, False),
])
async def test_turn_context_mutes_presentation_of_the_quiet_turn_only(message, display_kind, muted):
    """mute_notification_reply is what keeps the stream consumer, interim and progress messages and the
    long-running notice off the chat for a muted turn; the turn itself still runs."""
    assert _build(message, display_kind).mute_notification_reply is muted


@pytest.mark.asyncio
async def test_the_stored_text_decides_when_the_model_bound_message_has_context_in_front():
    """The gateway may put context before the model-bound message; the stored user text is the message the
    plugin injected. Seen live: the quiet MCP turn was posted because only the model-bound message was read."""
    assert _build(f"[context]\n{QUIET}", INTERNAL_NOTIFICATION_DISPLAY_KIND, persisted=QUIET).mute_notification_reply
    assert not _build(f"[context]\n{QUIET}", INTERNAL_NOTIFICATION_DISPLAY_KIND, persisted=PLAIN).mute_notification_reply
    assert not _build(QUIET, None, persisted=QUIET).mute_notification_reply
