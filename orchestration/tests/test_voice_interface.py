from __future__ import annotations

from pipeline.intent_parser import Intent
from pipeline.voice_interface import VoiceInterface


def test_voice_interface_dispatches_parsed_intent():
    seen: list[str] = []

    def dispatch(parsed):
        seen.append(parsed.intent)

    voice = VoiceInterface(dispatch_fn=dispatch)
    result = voice.handle_transcript("find the door")
    assert result.parsed.intent == Intent.FIND
    assert result.parsed.target == "door"
    assert seen == [Intent.FIND]


def test_voice_interface_can_require_wake_word():
    seen: list[str] = []

    def dispatch(parsed):
        seen.append(parsed.intent)

    voice = VoiceInterface(dispatch_fn=dispatch, require_wake_word=True, wake_words=("vision",))
    ignored = voice.handle_transcript("find the door")
    accepted = voice.handle_transcript("vision find the door")
    assert ignored.dispatched is False
    assert accepted.dispatched is True
    assert seen == [Intent.FIND]
