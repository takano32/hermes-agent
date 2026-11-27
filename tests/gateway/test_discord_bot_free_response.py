"""A free-response channel answers a bot's unmentioned message too, when bots are admitted at all.

``DISCORD_ALLOW_BOTS=mentions`` and the inline-mention gate for bot authors kept a free-response
channel closed to another bot unless it typed ``<@bot>``, though the channel is documented to answer
every message without a mention. Outside free-response channels both gates still apply."""

from types import SimpleNamespace
from unittest.mock import Mock

import discord
import pytest

from gateway.platforms.helpers import MessageDeduplicator
from plugins.platforms.discord.adapter import DiscordAdapter

FREE = 7
OTHER = 8


def _adapter(*, allow_bots: str = "mentions", free: str = str(FREE)) -> DiscordAdapter:
    adapter = object.__new__(DiscordAdapter)
    adapter.config = SimpleNamespace(extra={"free_response_channels": free})
    adapter._client = SimpleNamespace(user=SimpleNamespace(id=99, bot=True))
    adapter._dedup = MessageDeduplicator()
    adapter._get_allow_bots = Mock(return_value=allow_bots)
    adapter._is_allowed_user = Mock(return_value=True)
    adapter._text_batch_delay_seconds = 0.6
    adapter._text_batch_split_delay_seconds = 2.0
    adapter._bot_tag_debounce_until = {}
    return adapter


def _bot_post(channel_id: int, content: str, *, parent_id=None, mentions=None, ref=None):
    return SimpleNamespace(
        id=123 + channel_id, author=SimpleNamespace(id=42, bot=True),
        channel=SimpleNamespace(id=channel_id, name="", parent_id=parent_id),
        content=content, mentions=mentions or [], reference=ref, role_mentions=[],
        type=discord.MessageType.default,
    )


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("DISCORD_BOTS_REQUIRE_INLINE_MENTION", raising=False)
    monkeypatch.delenv("DISCORD_FREE_RESPONSE_CHANNELS", raising=False)
    monkeypatch.setattr(DiscordAdapter, "_refresh_live_gates", lambda self: None, raising=False)


@pytest.mark.parametrize("allow_bots", ["mentions", "all"])
def test_unmentioned_bot_post_is_admitted_in_free_response_channel(allow_bots):
    adapter = _adapter(allow_bots=allow_bots)
    admitted, _ = adapter._discord_message_admission(_bot_post(FREE, "hello, no mention"), claim=False)
    assert admitted is True


def test_thread_under_free_response_channel_is_free_too():
    adapter = _adapter()
    admitted, _ = adapter._discord_message_admission(
        _bot_post(555, "in a thread", parent_id=FREE), claim=False)
    assert admitted is True


def test_wildcard_free_response():
    adapter = _adapter(free="*")
    admitted, _ = adapter._discord_message_admission(_bot_post(OTHER, "anywhere"), claim=False)
    assert admitted is True


@pytest.mark.parametrize("allow_bots", ["mentions", "all"])
def test_other_channels_still_need_an_inline_mention(allow_bots):
    adapter = _adapter(allow_bots=allow_bots)
    admitted, _ = adapter._discord_message_admission(_bot_post(OTHER, "no mention"), claim=False)
    assert admitted is False
    admitted, _ = adapter._discord_message_admission(
        _bot_post(OTHER, "<@99> handoff", mentions=[adapter._client.user]), claim=False)
    assert admitted is True


def test_allow_bots_none_still_rejects_in_free_response_channel():
    adapter = _adapter(allow_bots="none")
    admitted, _ = adapter._discord_message_admission(_bot_post(FREE, "hello"), claim=False)
    assert admitted is False
