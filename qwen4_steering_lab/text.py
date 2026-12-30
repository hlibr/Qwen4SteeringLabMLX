"""Incremental text filtering for stop strings."""

from __future__ import annotations

from collections.abc import Sequence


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
