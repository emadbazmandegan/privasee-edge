"""
Safety Arbiter — Vision Assist
Converts fused (detection, depth) events into spoken alerts.

Rules (priority order):
  1. Imminent collision  — object < 0.5m, moving closer → speak immediately
  2. Near obstacle       — object 0.5–1.5m ahead → speak once, cooldown 5s
  3. Known person        — face match → speak name on entry
  4. Clear path          — no detections → confirm every 30s
  5. On command          — smart path triggered externally
"""

import time
from dataclasses import dataclass
from typing import Optional

IMMINENT_DIST_M = 0.5  # meters — trigger immediate alert
NEAR_DIST_M = 1.5  # meters — trigger near alert
NEAR_COOLDOWN_S = 5.0  # seconds between repeat near-alerts per class
CLEAR_CONFIRM_S = 30.0  # seconds between "clear path" confirmations


@dataclass
class Detection:
    label: str
    confidence: float
    distance_m: Optional[float]  # None if depth unavailable
    direction: str  # "ahead", "left", "right"
    bbox: tuple  # (x1, y1, x2, y2) normalized


class SafetyArbiter:
    def __init__(self, speak_fn):
        """
        speak_fn: callable(text: str, priority: int) — queues TTS output
                  priority 0 = immediate, 1 = normal, 2 = low
        """
        self.speak = speak_fn
        self._cooldowns: dict[str, float] = {}  # label -> last_spoke_time
        self._last_clear_time: float = 0.0
        self._known_faces_present: set[str] = set()

    @staticmethod
    def _fmt_distance(distance_m: float) -> str:
        return f"{distance_m:.1f} meters"

    def process_detections(self, detections: list[Detection]) -> None:
        now = time.monotonic()

        if not detections:
            if now - self._last_clear_time > CLEAR_CONFIRM_S:
                self.speak("clear path", priority=2)
                self._last_clear_time = now
            return

        self._last_clear_time = now  # reset clear timer when objects present

        for det in sorted(detections, key=lambda d: d.distance_m or 999):
            dist = det.distance_m
            label = det.label
            direction = det.direction

            if dist is None:
                continue

            if dist < IMMINENT_DIST_M:
                # Imminent — always speak, no cooldown
                self.speak(f"{label} - {self._fmt_distance(dist)}", priority=0)

            elif dist < NEAR_DIST_M:
                last = self._cooldowns.get(label, 0.0)
                if now - last > NEAR_COOLDOWN_S:
                    self.speak(f"{label} - {direction}, {self._fmt_distance(dist)}", priority=1)
                    self._cooldowns[label] = now

    def process_face(self, name: str, distance_m: Optional[float]) -> None:
        if name not in self._known_faces_present:
            dist_str = f", {self._fmt_distance(distance_m)}" if distance_m is not None else ""
            self.speak(f"{name}{dist_str}", priority=1)
            self._known_faces_present.add(name)

    def face_left_frame(self, name: str) -> None:
        self._known_faces_present.discard(name)

    def reset_cooldowns(self) -> None:
        self._cooldowns.clear()
        self._known_faces_present.clear()
