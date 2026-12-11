from __future__ import annotations

from abc import ABC, abstractmethod

from tts.types import TTSEngineConfig


class TTSEngine(ABC):
    backend_name = "base"

    def __init__(self, config: TTSEngineConfig) -> None:
        self.config = config

    @abstractmethod
    def speak(self, text: str) -> None:
        raise NotImplementedError

    def warmup(self) -> None:
        return None

    def close(self) -> None:
        return None
