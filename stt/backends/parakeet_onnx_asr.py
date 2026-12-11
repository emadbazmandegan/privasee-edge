from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

from stt.backends.base import STTEngine
from stt.types import STTResult


class ParakeetOnnxAsrEngine(STTEngine):
    """
    STT backend using `onnx-asr` with Parakeet TDT ONNX weights.

    Runtime dependency (optional):
      pip install "onnx-asr[cpu,hub]"
    """

    backend_name = "parakeet_onnx_asr"
    default_model_name = "nemo-parakeet-tdt-0.6b-v2"

    def __init__(self, config) -> None:  # type: ignore[override]
        super().__init__(config)
        try:
            import onnx_asr  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                'Parakeet backend requires onnx-asr. Install with: pip install "onnx-asr[cpu,hub]"'
            ) from exc

        model_name = (
            str(config.extra.get("model_name", self.default_model_name)).strip()
            or self.default_model_name
        )
        model_path = config.model_path.expanduser().resolve() if config.model_path is not None else None
        if model_path is not None and not model_path.exists():
            raise FileNotFoundError(f"Parakeet model path not found: {model_path}")

        self._onnx_asr = onnx_asr
        self._model = onnx_asr.load_model(
            model=model_name,
            path=str(model_path) if model_path is not None else None,
        )
        if config.use_vad:
            self._model = self._model.with_vad(onnx_asr.load_vad("silero"))

    @staticmethod
    def _normalize_output(output: Any) -> tuple[str, list[str]]:
        if isinstance(output, str):
            text = " ".join(output.strip().split())
            return text, [text] if text else []

        segments: list[str] = []
        try:
            iterator = iter(output)
        except TypeError:
            text = " ".join(str(output).strip().split())
            return text, [text] if text else []

        for item in iterator:
            seg_text = getattr(item, "text", None)
            if seg_text is None:
                seg_text = str(item)
            cleaned = " ".join(str(seg_text).strip().split())
            if cleaned:
                segments.append(cleaned)

        merged = " ".join(segments).strip()
        return merged, segments

    def transcribe_file(self, audio_path: Path) -> STTResult:
        path = self.require_audio_path(audio_path)
        kwargs: dict[str, Any] = {}
        if self.config.language:
            kwargs["language"] = self.config.language

        t0 = perf_counter()
        raw_output = self._model.recognize(str(path), **kwargs)
        latency_ms = (perf_counter() - t0) * 1000.0
        text, segments = self._normalize_output(raw_output)

        return STTResult(
            text=text,
            backend=self.backend_name,
            audio_path=path,
            latency_ms=latency_ms,
            language=self.config.language,
            segments=segments,
            raw={
                "language": self.config.language,
                "segments_count": len(segments),
                "use_vad": bool(self.config.use_vad),
            },
        )
