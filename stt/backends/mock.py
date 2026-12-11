from __future__ import annotations

from pathlib import Path
from time import perf_counter

from stt.backends.base import STTEngine
from stt.types import STTResult


class MockSTTEngine(STTEngine):
    backend_name = "mock"

    def transcribe_file(self, audio_path: Path) -> STTResult:
        path = self.require_audio_path(audio_path)
        t0 = perf_counter()

        override = str(self.config.extra.get("mock_text", "")).strip()
        if override:
            text = override
        else:
            inferred = path.stem.replace("_", " ").replace("-", " ").strip()
            text = inferred or "describe the scene"

        latency_ms = (perf_counter() - t0) * 1000.0
        return STTResult(
            text=text,
            backend=self.backend_name,
            audio_path=path,
            latency_ms=latency_ms,
            language=self.config.language,
            raw={"mode": "mock"},
        )
