from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class TriggerEvent:
    triggered: bool
    should_stop: bool = False
    source: str = "unknown"


class ButtonInputBackend(ABC):
    @abstractmethod
    def wait_for_trigger(self) -> TriggerEvent:
        raise NotImplementedError


class KeyboardEnterBackend(ButtonInputBackend):
    def __init__(self, *, prompt: str = "Press Enter to capture (q to quit): ") -> None:
        self._prompt = prompt

    def wait_for_trigger(self) -> TriggerEvent:
        try:
            line = input(self._prompt)
        except EOFError:
            return TriggerEvent(triggered=False, should_stop=True, source="keyboard_enter")
        if line.strip().lower() in {"q", "quit", "exit"}:
            return TriggerEvent(triggered=False, should_stop=True, source="keyboard_enter")
        return TriggerEvent(triggered=True, should_stop=False, source="keyboard_enter")


class MockButtonBackend(ButtonInputBackend):
    def __init__(self, events: Iterable[TriggerEvent]) -> None:
        self._events = list(events)
        self._index = 0

    def wait_for_trigger(self) -> TriggerEvent:
        if self._index >= len(self._events):
            return TriggerEvent(triggered=False, should_stop=True, source="mock_button")
        event = self._events[self._index]
        self._index += 1
        return event


class GPIOButtonBackend(ButtonInputBackend):
    def wait_for_trigger(self) -> TriggerEvent:
        raise NotImplementedError("GPIO backend is not implemented yet.")
