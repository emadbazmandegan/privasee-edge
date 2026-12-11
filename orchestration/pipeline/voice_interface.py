"""
Voice interface dispatcher.

This module accepts transcribed text, maps to intents, and forwards them to
the orchestration layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from audio.wake_word import WakeWordGate

from pipeline.intent_parser import ParsedIntent, parse_intent

IntentDispatchFn = Callable[[ParsedIntent], None]


@dataclass
class VoiceCommandResult:
    raw_text: str
    parsed: ParsedIntent
    dispatched: bool


class VoiceInterface:
    def __init__(
        self,
        dispatch_fn: IntentDispatchFn,
        *,
        require_wake_word: bool = False,
        wake_words: tuple[str, ...] | None = None,
    ) -> None:
        self._dispatch_fn = dispatch_fn
        self._wake_gate = WakeWordGate(enabled=require_wake_word, wake_words=wake_words)

    def handle_transcript(self, text: str) -> VoiceCommandResult:
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            parsed = ParsedIntent(intent="unknown", target=None)
            return VoiceCommandResult(raw_text=text, parsed=parsed, dispatched=False)

        if self._wake_gate.enabled and not self._wake_gate.detect(cleaned):
            parsed = ParsedIntent(intent="unknown", target=None)
            return VoiceCommandResult(raw_text=cleaned, parsed=parsed, dispatched=False)

        parsed = parse_intent(cleaned)
        self._dispatch_fn(parsed)
        return VoiceCommandResult(raw_text=cleaned, parsed=parsed, dispatched=True)
