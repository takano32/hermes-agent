"""Markdown-aware message chunking behind ``BasePlatformAdapter.truncate_message``."""

import re
from typing import Callable, Optional

from gateway.platforms.helpers import (
    fence_state_after, table_header_to_repeat, table_rollback_point, table_row_start)


def chunk_indicator(index: int, count: int) -> str:
    """The ``(n/N)`` marker for part *index* of *count*, on a line of its own.

    Glued onto the end of the chunk (``"… (1/2)"``) it read as the last words of the
    preceding line — most confusingly when a ``-#`` subtext footer follows, where the
    counter looked like part of the footer. A leading newline keeps it separate.
    """
    return f"\n({index}/{count})"


def _footer_block_start(text: str) -> int:
    """Offset where a trailing run of ``-#`` subtext lines starts, else -1.

    Discord renders ``-#`` as subtext; the harness puts its diagnostics footer there.
    The counter belongs above that block, not inside it, so it stays readable as body.
    """
    lines = text.split("\n")
    i = len(lines)
    while i > 0 and lines[i - 1].lstrip().startswith("-#"):
        i -= 1
    if i == len(lines) or i == 0:  # no subtext, or the chunk is nothing but subtext
        return -1
    return len("\n".join(lines[:i])) + 1


# Matches the marker line ``chunk_indicator`` writes — at the chunk end, or just above a
# trailing subtext footer, with or without MarkdownV2's paren escapes. Consumers strip
# through this instead of re-spelling the format (a kept marker ended up mid-reply).
CHUNK_INDICATOR_RE = re.compile(r"\n\\?\(\d+/\d+\\?\)(?=\n\n-#|\Z)")


def strip_chunk_indicator(text: str) -> str:
    """Remove the marker line, wherever a footer may have pushed it."""
    return CHUNK_INDICATOR_RE.sub("", text)


def _open_link_bracket(text: str) -> int:
    """Index of the ``[`` opening a Markdown link still unclosed at *text* end, else -1.

    Escaped brackets are plain text: platform formatters (Telegram MarkdownV2) escape
    literal ``[]()`` in prose, so an unescaped ``[...](…)`` run really is a link.
    """
    i, open_at, in_dest = 0, -1, False
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2  # skip the escaped char (or an escaped backslash)
            continue
        if in_dest:
            if ch == ")":
                in_dest = False
                open_at = -1
        elif ch == "[":
            if open_at < 0:
                open_at = i
        elif ch == "]":
            if open_at >= 0 and text.startswith("(", i + 1):
                in_dest = True
                i += 1
            else:
                open_at = -1  # lone "]" without "(" — not a link start
        i += 1
    return open_at


def chunk_markdown_message(content: str, max_length: int = 4096,
                           len_fn: Optional[Callable[[str], int]] = None) -> list[str]:
    """Split *content* into chunks of at most *max_length* ``len_fn`` units (``utf16_len`` for
    Telegram). A split inside a fence closes it and reopens it (same language tag) in the next
    chunk; splits retreat out of inline code spans and Markdown links; a pipe table moves whole
    to the next chunk when it fits, else splits between rows and repeats its header. Multi-chunk
    output gets ``(1/3)`` indicators."""
    from gateway.platforms.base import _custom_unit_to_cp  # base imports this module lazily
    _len = len_fn or len
    if _len(content) <= max_length:
        return [content]
    INDICATOR_RESERVE = 12   # room for "\n(XXX/XXX)" once MarkdownV2-escaped to "\n\(XXX/XXX\)"
    FENCE_CLOSE = "\n```"
    # Balanced split: decide the chunk count up front and aim each split at an equal share.
    # Filling every chunk to the cap and dumping the remainder orphaned a stub — a long reply
    # whose footer was pushed past the limit became a second message holding only the footer.
    # ``max_length`` stays the hard cap; ``target`` only chooses where a split aims.
    _usable = max(1, max_length - INDICATOR_RESERVE)
    _parts = max(2, -(-_len(content) // _usable))
    _target = min(max_length, -(-_len(content) // _parts) + INDICATOR_RESERVE)
    chunks: list[str] = []
    remaining = content
    carry_lang: Optional[str] = None  # language tag ("" ok) when previous chunk ended mid-fence
    carry_header: Optional[str] = None  # table header + separator when it ended mid-table
    while remaining:
        prefix = f"```{carry_lang}\n" if carry_lang is not None else ""
        if carry_header:
            prefix = f"{carry_header}\n"
        # Body budget after prefix/fence/indicator; floored so a tiny max_length can't stall.
        headroom = max_length - INDICATOR_RESERVE - _len(prefix) - _len(FENCE_CLOSE)
        headroom = min(headroom, _target - _len(prefix) - _len(FENCE_CLOSE))
        if headroom < 1:
            headroom = max(1, max_length // 2)
        # Remainder fits in one final chunk; close a reopened fence if still open.
        if _len(prefix) + _len(remaining) <= max_length - INDICATOR_RESERVE:
            final_chunk = prefix + remaining
            if carry_lang is not None and fence_state_after(remaining, True, carry_lang)[0]:
                final_chunk += FENCE_CLOSE
            chunks.append(final_chunk)
            break
        # Natural split (newline, then space); a custom _len budget maps to a codepoint offset.
        _cp_limit = (
            _custom_unit_to_cp(remaining, headroom, _len) if _len is not len else headroom)
        region = remaining[:_cp_limit]
        split_at = region.rfind("\n")
        if split_at < _cp_limit // 2:
            split_at = region.rfind(" ")
        if split_at < 1:
            # Floor at one codepoint: a zero _cp_limit (max_length 0/1, or a surrogate pair
            # wider than the utf16 budget) would never shrink ``remaining``; overshooting beats
            # a hang.
            split_at = max(1, _cp_limit)
        # Don't split inside an inline code span or an open Markdown link:
        # an unpaired backtick breaks MarkdownV2, and a cut between "[" and
        # its closing ")" strands a half link in each chunk. One guard's
        # retreat can re-expose the other's hazard in the shorter candidate
        # (retreating past the "[" may also cross a backtick), so the guards
        # settle split_at to a fixed point; it strictly decreases per move,
        # which guarantees termination.
        while True:
            candidate = remaining[:split_at]
            moved = False
            backtick_count = candidate.count("`") - candidate.count("\\`")
            if backtick_count % 2 == 1:
                last_bt = candidate.rfind("`")
                while last_bt > 0 and candidate[last_bt - 1] == "\\":
                    last_bt = candidate.rfind("`", 0, last_bt)
                if last_bt > 0:
                    safe_split = max(
                        candidate.rfind(" ", 0, last_bt), candidate.rfind("\n", 0, last_bt))
                    if safe_split > _cp_limit // 4:
                        split_at = safe_split
                        moved = True
            link_lb = _open_link_bracket(candidate)
            if link_lb > 0:
                safe_split = max(
                    candidate.rfind(" ", 0, link_lb), candidate.rfind("\n", 0, link_lb))
                if safe_split > _cp_limit // 4:
                    split_at = safe_split
                    moved = True
            if not moved:
                break
        # Pipe tables: move a split that lands mid-table to before the header when the
        # whole table fits a fresh chunk; a larger table splits between rows and the next
        # chunk repeats its header (``carry_header``). Fenced pipes are not tables.
        if not fence_state_after(remaining[:split_at], carry_lang is not None, carry_lang or "")[0]:
            # A continuation chunk's header lives only in ``prefix``; let the row check see it.
            if carry_header:
                row_start = table_row_start(prefix + remaining, len(prefix) + split_at) - len(prefix)
                split_at = row_start if row_start >= 1 else split_at  # first row of remaining: oversized
            else:
                split_at = table_row_start(remaining, split_at)
            split_at = table_rollback_point(
                remaining, split_at, lambda t: _len(t) <= max_length - INDICATOR_RESERVE)
        chunk_body = remaining[:split_at]
        remaining = remaining[split_at:].lstrip()
        full_chunk = prefix + chunk_body
        # Walk only chunk_body (not the prepended prefix) for the fence state.
        in_code, lang = fence_state_after(chunk_body, carry_lang is not None, carry_lang or "")
        carry_lang = lang if in_code else None
        carry_header = None if in_code else table_header_to_repeat(full_chunk, remaining, max_length // 4, _len)
        # Close the orphaned fence so the chunk stands alone.
        chunks.append(full_chunk + FENCE_CLOSE if in_code else full_chunk)
    if len(chunks) > 1:
        count = len(chunks)
        numbered = []
        for index, chunk in enumerate(chunks, start=1):
            marker = chunk_indicator(index, count)
            # The last chunk may end in the "-#" subtext footer: put the counter above it
            # so it reads as body text, and keep the footer as the message's last block.
            at = _footer_block_start(chunk) if index == count else -1
            if at > 0:
                body, footer = chunk[:at].rstrip("\n"), chunk[at:]
                numbered.append(f"{body}{marker}\n\n{footer}" if body else f"{marker.lstrip()}\n\n{footer}")
            else:
                numbered.append(chunk.rstrip() + marker)
        chunks = numbered
    return chunks
