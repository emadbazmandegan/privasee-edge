from __future__ import annotations

from pathlib import Path

import numpy as np

from apps.runtime.config import AppConfig
from apps.runtime.raw_debug_route import can_use_raw_debug_route, run_raw_debug_cycle
from apps.runtime.runtime_types import CaptureResult, QuestionAudioResult
from stt.types import STTResult


class _FakeImageSource:
    def capture(self, *, image_bytes=None, image_name=None):
        _ = image_bytes, image_name
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        return CaptureResult(
            frame_rgb=frame,
            source="fake-image",
            image_name="fake.jpg",
            image_path=None,
        )


class _FakeRecorder:
    def capture(self) -> QuestionAudioResult:
        return QuestionAudioResult(wav_path=Path("/tmp/fake.wav"), duration_s=1.0)


class _FakeSTT:
    def transcribe_file(self, audio_path: Path) -> STTResult:
        return STTResult(
            text="what is in this image",
            backend="mock",
            audio_path=audio_path,
            latency_ms=7.0,
        )


class _FakeTTS:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def speak(self, text: str, priority: int = 1) -> None:
        _ = priority
        self.calls.append(text)


class _FakeVizCap:
    def __init__(self, *, caption: str, raw_caption: str) -> None:
        self._caption = caption
        self._raw_caption = raw_caption

    def caption_frame(
        self,
        frame_rgb: np.ndarray,
        transcript_hint: str | None = None,
        *,
        use_yolo: bool | None = None,
        use_ocr: bool | None = None,
    ) -> dict[str, object]:
        _ = frame_rgb, transcript_hint, use_yolo, use_ocr
        return {
            "caption": self._caption,
            "raw_caption": self._raw_caption,
            "latency_ms": 22.0,
            "fallback_applied": True,
            "fallback_candidate": "A person near a doorway.",
            "prompt": "Question prompt sent to vizcap.",
        }


class _FakeRunner:
    def __init__(self, *, caption: str, raw_caption: str) -> None:
        self.config = AppConfig()
        self.config.vlm.mode = "vizcap"
        self._image_source = _FakeImageSource()
        self._audio_recorder = _FakeRecorder()
        self._stt_engine = _FakeSTT()
        self._vizcap = _FakeVizCap(caption=caption, raw_caption=raw_caption)
        self._smart_path = None
        self._tts = _FakeTTS()
        self.startup_diagnostics = {"ok": True, "errors": []}

    def _startup_snapshot(self) -> dict[str, object]:
        return {"ok": True}


class _FakeDirectVLM:
    def ask(self, frame_rgb, prompt: str) -> str:
        _ = frame_rgb, prompt
        return "Direct probe answer from VLM."


class _FakeVizCapWithDirect(_FakeVizCap):
    def __init__(self, *, caption: str, raw_caption: str) -> None:
        super().__init__(caption=caption, raw_caption=raw_caption)
        self._captioner = type(
            "_FakeCaptioner",
            (),
            {"smart": type("_FakeSmart", (), {"_vlm_model": _FakeDirectVLM()})()},
        )()


class _FakeRunnerWithDirectProbe(_FakeRunner):
    def __init__(self, *, caption: str, raw_caption: str) -> None:
        super().__init__(caption=caption, raw_caption=raw_caption)
        self._vizcap = _FakeVizCapWithDirect(caption=caption, raw_caption=raw_caption)


class _FakeDirectVLMWithTemperature:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def ask(self, frame_rgb, prompt: str, *, temperature: float = 0.1) -> str:
        _ = frame_rgb, prompt
        self.calls.append(float(temperature))
        return "Direct probe answer with temperature."


class _FakeVizCapWithDirectTemperature(_FakeVizCap):
    def __init__(self, *, caption: str, raw_caption: str, model: _FakeDirectVLMWithTemperature) -> None:
        super().__init__(caption=caption, raw_caption=raw_caption)
        self._captioner = type(
            "_FakeCaptionerTemp",
            (),
            {"smart": type("_FakeSmartTemp", (), {"_vlm_model": model})()},
        )()


class _FakeRunnerWithDirectProbeTemperature(_FakeRunner):
    def __init__(self, *, caption: str, raw_caption: str) -> None:
        super().__init__(caption=caption, raw_caption=raw_caption)
        self.direct_model = _FakeDirectVLMWithTemperature()
        self._vizcap = _FakeVizCapWithDirectTemperature(
            caption=caption,
            raw_caption=raw_caption,
            model=self.direct_model,
        )


def test_can_use_raw_debug_route_true_for_runner_with_required_internals():
    runner = _FakeRunner(caption="caption", raw_caption="raw")
    assert can_use_raw_debug_route(runner) is True


def test_raw_debug_route_returns_raw_caption_without_fallback_substitution():
    runner = _FakeRunner(
        caption="I cannot tell from this image.",
        raw_caption="I cannot tell from this image.",
    )
    result = run_raw_debug_cycle(runner)

    assert result.success is True
    assert result.vlm_answer == "I cannot tell from this image."
    assert result.metadata["debug_raw_route"] is True
    assert result.metadata["debug_raw_source"] == "vizcap"
    assert result.metadata["debug_raw_answer_source"] == "vizcap_raw"
    assert result.metadata["vlm_backend"] == "vizcap_raw_debug"
    assert result.metadata["vlm_debug_probe_available"] is False
    assert result.metadata["vlm_debug_probe_backend"] == "none"
    assert result.metadata["vlm_debug_probe_error"] == "direct VLM probe unavailable"
    assert result.metadata["vizcap_prompt"] == "Question prompt sent to vizcap."
    assert runner._tts.calls and runner._tts.calls[-1] == "I cannot tell from this image."


def test_raw_debug_route_uses_caption_if_raw_caption_is_empty():
    runner = _FakeRunner(
        caption="A person in a hallway.",
        raw_caption="",
    )
    result = run_raw_debug_cycle(runner)

    assert result.success is True
    assert result.vlm_answer == "A person in a hallway."
    assert result.metadata["vizcap_raw_caption"] == ""
    assert result.metadata["vizcap_caption"] == "A person in a hallway."


def test_raw_debug_route_direct_probe_reports_vlm_internal_output():
    runner = _FakeRunnerWithDirectProbe(
        caption="I cannot tell from this image.",
        raw_caption="I cannot tell from this image.",
    )
    result = run_raw_debug_cycle(runner)

    assert result.success is True
    assert result.vlm_answer == "Direct probe answer from VLM."
    assert result.metadata["debug_raw_answer_source"] == "direct_probe"
    assert result.metadata["vlm_debug_probe_available"] is True
    assert result.metadata["vlm_debug_probe_backend"] == "vizcap_internal_direct"
    assert result.metadata["vlm_debug_probe_answer"] == "Direct probe answer from VLM."
    assert result.metadata["vlm_debug_probe_matches_returned"] is True


def test_raw_debug_route_passes_debug_temperature_to_supported_direct_probe():
    runner = _FakeRunnerWithDirectProbeTemperature(
        caption="I cannot tell from this image.",
        raw_caption="I cannot tell from this image.",
    )
    result = run_raw_debug_cycle(runner, debug_temperature=0.65)

    assert result.success is True
    assert result.vlm_answer == "Direct probe answer with temperature."
    assert result.metadata["vlm_debug_temperature_requested"] == 0.65
    assert result.metadata["vlm_debug_temperature_applied"] is True
    assert result.metadata["debug_vlm_temperature_requested"] == 0.65
    assert runner.direct_model.calls
    assert runner.direct_model.calls[-1] == 0.65
