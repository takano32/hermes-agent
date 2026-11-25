"""The ``(n/N)`` marker sits on its own line, above a ``-#`` subtext footer.

Glued to the body as ``"… (1/2)"`` the counter read as part of the last line, and right
before/after the harness's ``-#`` diagnostics footer it looked like part of the footer.
"""

from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.base_chunking import (
    CHUNK_INDICATOR_RE, chunk_indicator, strip_chunk_indicator)

FOOTER = "-# model: m / effort: max / ctx: 12.3k/1.0M[2%] / version: v1"


def _long_body(lines: int = 900) -> str:
    return "本文です。\n" * lines


def test_marker_is_a_line_of_its_own():
    assert chunk_indicator(1, 3) == "\n(1/3)"


def test_every_chunk_ends_with_the_marker_on_a_new_line():
    chunks = BasePlatformAdapter.truncate_message(_long_body(), 2000)

    assert len(chunks) > 1
    for index, chunk in enumerate(chunks, start=1):
        assert chunk.endswith(f"\n({index}/{len(chunks)})"), chunk[-30:]
        assert not chunk.endswith(f" ({index}/{len(chunks)})")


def test_last_chunk_keeps_the_subtext_footer_last_with_the_marker_above_it():
    chunks = BasePlatformAdapter.truncate_message(_long_body() + "\n" + FOOTER, 2000)

    assert len(chunks) > 1
    tail = chunks[-1]
    assert tail.endswith(FOOTER)
    assert f"({len(chunks)}/{len(chunks)})\n\n{FOOTER}" in tail


def test_strip_chunk_indicator_handles_both_positions():
    plain = "body" + chunk_indicator(2, 2)
    footed = "body" + chunk_indicator(2, 2) + "\n\n" + FOOTER

    assert strip_chunk_indicator(plain) == "body"
    assert strip_chunk_indicator(footed) == "body\n\n" + FOOTER
    assert not CHUNK_INDICATOR_RE.search(strip_chunk_indicator(footed))


def test_strip_chunk_indicator_leaves_escaped_markers_and_prose_alone():
    # Telegram escapes the parens; the stripper must still recognise its own marker.
    assert strip_chunk_indicator("body\n\\(1/2\\)") == "body"
    # A parenthesised number in the body is not a marker.
    assert strip_chunk_indicator("see (1/2) below") == "see (1/2) below"
