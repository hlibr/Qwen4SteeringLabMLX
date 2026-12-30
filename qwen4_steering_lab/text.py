"""Incremental text filtering for stop strings."""

from __future__ import annotations

from __future__ import annotations

from collections.abc import Sequence

REPLACEMENT_CHAR = "�"


def strip_trailing_replacement(text: str) -> str:
    """Drop trailing U+FFFD characters that stand in for incomplete text.

    Byte-level tokenizers decode a multi-byte character that is split across
    several tokens (emoji, rare CJK, ...) as one or more U+FFFD replacement
    characters until its last byte arrives. Feeding the stop buffer only the
    text without that incomplete tail means such characters are emitted whole
    in one piece once they complete, instead of leaking a stray ``\ufffd``
    into the stream. Interior replacement characters are left untouched, and
    the text is a prefix of the raw decode, so positions stay consistent.
    """
    return text.rstrip(REPLACEMENT_CHAR)


class StopTextBuffer:
    """Emit decoded text while holding back a possible partial stop match.

    The caller feeds the *complete* decoded completion so far. ``feed`` returns
    the newly safe text and whether a stop string was found. ``flush`` releases
    any held-back tail when generation ends without a stop string.
    """

    def __init__(self, stops: Sequence[str]):
        self.stops = tuple(s for s in stops if s)
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.emitted_len = 0
        self.finished = False

    def feed(self, full_text: str) -> tuple[str, bool]:
        if self.finished:
            return "", True

        if not self.stops:
            piece = full_text[self.emitted_len :]
            self.emitted_len = len(full_text)
            return piece, False

        best_idx = None
        for stop in self.stops:
            idx = full_text.find(stop)
            if idx != -1 and (best_idx is None or idx < best_idx):
                best_idx = idx
        if best_idx is not None:
            self.finished = True
            emit_to = max(self.emitted_len, best_idx)
            piece = full_text[self.emitted_len : emit_to]
            self.emitted_len = emit_to
            return piece, True

        # A stop string can only start in the last len(stop)-1 characters.
        safe_len = max(self.emitted_len, len(full_text) - self.max_len + 1)
        safe_len = min(safe_len, len(full_text))
        piece = full_text[self.emitted_len : safe_len]
        self.emitted_len = safe_len
        return piece, False

    def flush(self, full_text: str) -> str:
        if self.finished:
            return ""
        piece = full_text[self.emitted_len :]
        self.emitted_len = len(full_text)
        return piece


class ThinkingChannelRouter:
    """Route a stop-buffered text stream into reasoning and content channels.

    The caller recomputes the full visible text each step as an ordered list of
    ``(channel, text)`` segments (channel is ``"reasoning"`` or ``"content"``)
    and feeds the newly emitted contiguous piece. Pieces are split at segment
    boundaries, so a piece that spans the reasoning/reply transition produces
    one reasoning chunk followed by one content chunk, in stream order.

    Leading whitespace of each channel is dropped until the channel's first
    non-whitespace text, so the reply does not begin with the newline the model
    emits right after the closing think tag. The internal cursor counts raw
    characters, so tracking stays correct even for dropped whitespace.
    """

    def __init__(self) -> None:
        self.consumed = 0
        self.started: set[str] = set()
        self.reasoning_parts: list[str] = []
        self.content_parts: list[str] = []

    @property
    def reasoning(self) -> str:
        return "".join(self.reasoning_parts)

    @property
    def content(self) -> str:
        return "".join(self.content_parts)

    def route(
        self, segments: Sequence[tuple[str, str]], piece: str
    ) -> list[tuple[str, str]]:
        if not piece:
            return []
        start = self.consumed
        end = start + len(piece)
        raw: list[tuple[str, str]] = []
        offset = 0
        for channel, text in segments:
            seg_start = offset
            seg_end = offset + len(text)
            offset = seg_end
            if seg_end <= start:
                continue
            if seg_start >= end:
                break
            chunk = text[max(seg_start, start) - seg_start : min(seg_end, end) - seg_start]
            if chunk:
                raw.append((channel, chunk))

        out: list[tuple[str, str]] = []
        for channel, chunk in raw:
            if channel in self.started:
                out.append((channel, chunk))
                continue
            stripped = chunk.lstrip()
            if not stripped:
                continue
            self.started.add(channel)
            out.append((channel, stripped))

        self.consumed = end
        for channel, chunk in out:
            if channel == "reasoning":
                self.reasoning_parts.append(chunk)
            else:
                self.content_parts.append(chunk)
        return out
