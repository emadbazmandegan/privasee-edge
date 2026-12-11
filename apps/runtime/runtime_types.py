from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CaptureResult:
    frame_rgb: np.ndarray
    source: str
    image_path: Path | None = None
    image_name: str | None = None
    captured_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class QuestionAudioResult:
    wav_path: Path
    duration_s: float
    captured_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class PipelineResult:
    success: bool
    capture_source: str = ""
    image_name: str = ""
    image_path: Path | None = None
    audio_path: Path | None = None
    stt_text: str = ""
    vlm_prompt: str = ""
    vlm_answer: str = ""
    error: str = ""
    latency_ms: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "capture_source": self.capture_source,
            "image_name": self.image_name,
            "image_path": str(self.image_path) if self.image_path is not None else None,
            "audio_path": str(self.audio_path) if self.audio_path is not None else None,
            "stt_text": self.stt_text,
            "vlm_prompt": self.vlm_prompt,
            "vlm_answer": self.vlm_answer,
            "error": self.error,
            "latency_ms": {k: round(float(v), 3) for k, v in self.latency_ms.items()},
            "metadata": dict(self.metadata),
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat(),
        }
