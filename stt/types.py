from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class STTEngineConfig:
    backend: str = "parakeet_onnx_asr"
    model_path: Path | None = None
    language: str | None = None
    use_vad: bool = False
    sample_rate_hz: int = 16_000
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class STTResult:
    text: str
    backend: str
    audio_path: Path
    latency_ms: float
    language: str | None = None
    confidence: float | None = None
    segments: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
