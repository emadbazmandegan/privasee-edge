"""
Wake-word gate helper for transcript-driven control.
"""

from __future__ import annotations


class WakeWordGate:
    def __init__(self, *, enabled: bool = False, wake_words: tuple[str, ...] | None = None) -> None:
        self.enabled = enabled
        self.wake_words = tuple(
            w.strip().lower() for w in (wake_words or ("vision", "assistant")) if w.strip()
        )

    def detect(self, text: str) -> bool:
        if not self.enabled:
            return True
        lowered = text.lower()
        return any(word in lowered for word in self.wake_words)
