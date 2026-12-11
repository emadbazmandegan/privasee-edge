"""
Unit tests for SafetyArbiter — no hardware required
"""

import time

from pipeline.safety_arbiter import Detection, SafetyArbiter


class FakeSpeaker:
    def __init__(self):
        self.calls = []

    def speak(self, text, priority=1):
        self.calls.append((text, priority))


def test_imminent_triggers_priority_zero():
    s = FakeSpeaker()
    arb = SafetyArbiter(speak_fn=s.speak)
    arb.process_detections(
        [Detection("step", 0.9, distance_m=0.3, direction="ahead", bbox=(0, 0, 1, 1))]
    )
    assert len(s.calls) == 1
    assert s.calls[0][1] == 0  # priority 0 = immediate


def test_near_triggers_once_then_cooldown():
    s = FakeSpeaker()
    arb = SafetyArbiter(speak_fn=s.speak)
    det = Detection("chair", 0.9, distance_m=1.0, direction="left", bbox=(0, 0, 1, 1))
    arb.process_detections([det])
    arb.process_detections([det])  # second call — should be suppressed by cooldown
    assert len(s.calls) == 1


def test_clear_path_spoken_after_timeout():
    s = FakeSpeaker()
    arb = SafetyArbiter(speak_fn=s.speak)
    arb._last_clear_time = time.monotonic() - 31  # simulate 31s ago
    arb.process_detections([])
    assert any("clear" in c[0] for c in s.calls)


def test_face_spoken_once():
    s = FakeSpeaker()
    arb = SafetyArbiter(speak_fn=s.speak)
    arb.process_face("Alice", distance_m=2.0)
    arb.process_face("Alice", distance_m=2.0)  # second call — suppressed
    assert len(s.calls) == 1
    assert "Alice" in s.calls[0][0]


def test_face_re_announced_after_leaving():
    s = FakeSpeaker()
    arb = SafetyArbiter(speak_fn=s.speak)
    arb.process_face("Bob", distance_m=1.5)
    arb.face_left_frame("Bob")
    arb.process_face("Bob", distance_m=1.5)  # should speak again
    assert len(s.calls) == 2


def test_intent_parser_describe():
    from pipeline.intent_parser import Intent, parse_intent

    assert parse_intent("what do I see").intent == Intent.DESCRIBE
    assert parse_intent("describe the scene").intent == Intent.DESCRIBE


def test_intent_parser_find():
    from pipeline.intent_parser import Intent, parse_intent

    result = parse_intent("find the door")
    assert result.intent == Intent.FIND
    assert result.target == "door"


def test_intent_parser_read():
    from pipeline.intent_parser import Intent, parse_intent

    assert parse_intent("read this").intent == Intent.READ
    assert parse_intent("what does it say").intent == Intent.READ
