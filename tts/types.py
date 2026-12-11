from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TTSEngineConfig:
    backend: str = "piper"
    voice: str = "amy-low"
    model_path: Path | None = None
    config_path: Path | None = None
    piper_binary: Path | None = None
    playback_binary: Path | None = None
    playback_device: str | None = None
    output_dir: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)
