from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from stt.types import STTEngineConfig, STTResult


class STTEngine(ABC):
    backend_name = "base"

    def __init__(self, config: STTEngineConfig) -> None:
        self.config = config

    @staticmethod
    def require_audio_path(audio_path: Path) -> Path:
        path = audio_path.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Audio path must be a file: {path}")
        return path

    @abstractmethod
    def transcribe_file(self, audio_path: Path) -> STTResult:
        raise NotImplementedError

    def close(self) -> None:
        return None
