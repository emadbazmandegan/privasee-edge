from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pipeline.smart_path import SmartPathQAResult

import apps.runtime.pipeline as runtime_pipeline
from apps.runtime.config import AppConfig
from apps.runtime.pipeline import PrivaseeCycleRunner
from apps.runtime.runtime_types import CaptureResult, QuestionAudioResult
from stt.types import STTResult


class _FakeImageSource:
    def __init__(self) -> None:
        self.closed = False

    def capture(self, *, image_bytes=None, image_name=None):
        _ = image_bytes, image_name
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        return CaptureResult(frame_rgb=frame, source="fake-image", image_name="fake.png")

    def close(self) -> None:
        self.closed = True


class _FakeRecorder:
    def __init__(self, wav_path: Path) -> None:
        self._wav_path = wav_path

    def capture(self) -> QuestionAudioResult:
        self._wav_path.parent.mkdir(parents=True, exist_ok=True)
        self._wav_path.write_bytes(b"RIFF....WAVE")
        return QuestionAudioResult(wav_path=self._wav_path, duration_s=1.0)


class _FakeSTT:
    def __init__(self) -> None:
        self.closed = False
        self.calls: list[Path] = []

    def transcribe_file(self, audio_path: Path) -> STTResult:
        self.calls.append(audio_path)
        return STTResult(
            text="what is in front of me",
            backend="mock",
            audio_path=audio_path,
            latency_ms=12.0,
        )

    def close(self) -> None:
        self.closed = True


class _FakeSmartPath:
    def __init__(self) -> None:
        self.config = SimpleNamespace(simulate=True)
        self.last_question = ""
        self.closed = False
        self.answer_calls = 0

    def answer_visual_question(self, question: str, frame_rgb=None):
        _ = frame_rgb
        self.last_question = question
        self.answer_calls += 1
        return SmartPathQAResult(
            answer="There is a hallway ahead.", route="open", attempts=1, latency_ms=18.0
        )

    def close(self) -> None:
        self.closed = True


class _FakeTTS:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.closed = False
        self.warmup_calls = 0
        self.drain_calls = 0

    def speak(self, text: str, priority: int = 1) -> None:
        _ = priority
        self.calls.append(text)

    def warmup(self) -> None:
        self.warmup_calls += 1

    def drain(self, timeout_s: float = 2.0) -> None:
        _ = timeout_s
        self.drain_calls += 1

    def close(self) -> None:
        self.closed = True


class _FakeVizCap:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool | None, bool | None]] = []
        self.closed = False

    def caption_frame(
        self,
        frame_rgb: np.ndarray,
        transcript_hint: str | None = None,
        *,
        use_yolo: bool | None = None,
        use_ocr: bool | None = None,
    ) -> dict[str, object]:
        _ = frame_rgb
        hint = " ".join(str(transcript_hint or "").strip().split())
        self.calls.append((hint, use_yolo, use_ocr))
        return {
            "caption": "ViziCap answer for user question.",
            "raw_caption": "ViziCap answer for user question.",
            "latency_ms": 22.5,
            "fallback_applied": False,
            "fallback_candidate": "",
            "request_hint": hint,
        }

    def close(self) -> None:
        self.closed = True


class _FakeVizCapFallback(_FakeVizCap):
    def caption_frame(
        self,
        frame_rgb: np.ndarray,
        transcript_hint: str | None = None,
        *,
        use_yolo: bool | None = None,
        use_ocr: bool | None = None,
    ) -> dict[str, object]:
        _ = frame_rgb
        hint = " ".join(str(transcript_hint or "").strip().split())
        self.calls.append((hint, use_yolo, use_ocr))
        return {
            "caption": "I cannot tell from this image.",
            "raw_caption": "Sentence 1: Describe the primary subject...",
            "latency_ms": 33.0,
            "fallback_applied": True,
            "fallback_candidate": "A person is near the doorway.",
            "request_hint": hint,
        }


class _FakeVizCapFallbackNoCandidate(_FakeVizCap):
    def caption_frame(
        self,
        frame_rgb: np.ndarray,
        transcript_hint: str | None = None,
        *,
        use_yolo: bool | None = None,
        use_ocr: bool | None = None,
    ) -> dict[str, object]:
        _ = frame_rgb
        hint = " ".join(str(transcript_hint or "").strip().split())
        self.calls.append((hint, use_yolo, use_ocr))
        return {
            "caption": "I cannot tell from this image.",
            "raw_caption": "A dim indoor hallway with a doorway and wall-mounted sign.",
            "latency_ms": 28.0,
            "fallback_applied": True,
            "fallback_candidate": "",
            "request_hint": hint,
        }


class _FakeVizCapFallbackSequence(_FakeVizCap):
    def __init__(self) -> None:
        super().__init__()
        self._count = 0

    def caption_frame(
        self,
        frame_rgb: np.ndarray,
        transcript_hint: str | None = None,
        *,
        use_yolo: bool | None = None,
        use_ocr: bool | None = None,
    ) -> dict[str, object]:
        _ = frame_rgb
        hint = " ".join(str(transcript_hint or "").strip().split())
        self.calls.append((hint, use_yolo, use_ocr))
        self._count += 1
        if self._count == 1:
            return {
                "caption": "I cannot tell from this image.",
                "raw_caption": "Sentence 1: Describe the primary subject...",
                "latency_ms": 30.0,
                "fallback_applied": True,
                "fallback_candidate": "A person is near the doorway.",
                "request_hint": hint,
            }
        return {
            "caption": "I cannot tell from this image.",
            "raw_caption": "A corridor with a light source at the far end.",
            "latency_ms": 29.0,
            "fallback_applied": True,
            "fallback_candidate": "",
            "request_hint": hint,
        }


class _FakeVizCapUncertainNoFallbackFlag(_FakeVizCap):
    def caption_frame(
        self,
        frame_rgb: np.ndarray,
        transcript_hint: str | None = None,
        *,
        use_yolo: bool | None = None,
        use_ocr: bool | None = None,
    ) -> dict[str, object]:
        _ = frame_rgb
        hint = " ".join(str(transcript_hint or "").strip().split())
        self.calls.append((hint, use_yolo, use_ocr))
        return {
            "caption": "I cannot tell from this image.",
            "raw_caption": "Sentence 1: Describe the primary subject...",
            "latency_ms": 31.0,
            "fallback_applied": False,
            "fallback_candidate": "",
            "yolo_labels": "door, hallway",
            "request_hint": hint,
        }


class _FakeVizCapUncertainMinimal(_FakeVizCap):
    def caption_frame(
        self,
        frame_rgb: np.ndarray,
        transcript_hint: str | None = None,
        *,
        use_yolo: bool | None = None,
        use_ocr: bool | None = None,
    ) -> dict[str, object]:
        _ = frame_rgb
        hint = " ".join(str(transcript_hint or "").strip().split())
        self.calls.append((hint, use_yolo, use_ocr))
        return {
            "caption": "I cannot tell from this image.",
            "raw_caption": "I cannot tell from this image.",
            "latency_ms": 31.0,
            "fallback_applied": False,
            "fallback_candidate": "",
            "request_hint": hint,
        }


def test_cycle_runner_runs_end_to_end(tmp_path: Path):
    cfg = AppConfig()
    image = _FakeImageSource()
    stt = _FakeSTT()
    smart = _FakeSmartPath()
    tts = _FakeTTS()
    recorder = _FakeRecorder(tmp_path / "question.wav")

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=image,
        stt_engine=stt,
        smart_path=smart,
        tts_output=tts,
        audio_recorder=recorder,
    )
    result = runner.run_cycle()
    runner.close()

    assert result.success is True
    assert result.stt_text == "what is in front of me"
    assert result.vlm_prompt.startswith("User question (from speech): what is in front of me")
    assert result.vlm_answer == "There is a hallway ahead."
    assert smart.last_question == result.vlm_prompt
    assert tts.calls and tts.calls[-1] == result.vlm_answer
    assert image.closed is True
    assert stt.closed is True
    assert smart.closed is True
    assert tts.closed is True


def test_cycle_runner_applies_startup_warmup_and_surfaces_metadata(tmp_path: Path):
    cfg = AppConfig()
    cfg.runtime.preload_models = True
    cfg.runtime.autowarm = True
    cfg.runtime.fail_fast_on_startup_error = True

    image = _FakeImageSource()
    stt = _FakeSTT()
    smart = _FakeSmartPath()
    tts = _FakeTTS()
    recorder = _FakeRecorder(tmp_path / "question.wav")

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=image,
        stt_engine=stt,
        smart_path=smart,
        tts_output=tts,
        audio_recorder=recorder,
    )
    result = runner.run_cycle()
    startup_snapshot = dict(runner.startup_diagnostics)
    runner.close()

    assert startup_snapshot["ok"] is True
    steps = startup_snapshot["steps"]
    assert "preload_models" in steps
    assert "warm_stt" in steps
    assert "warm_vlm" in steps
    assert "warm_tts" in steps
    assert stt.calls and len(stt.calls) >= 2
    assert smart.answer_calls >= 2
    assert tts.warmup_calls == 1
    assert tts.drain_calls == 1
    assert result.metadata["startup_ok"] is True
    assert "startup" in result.metadata
    assert result.metadata["startup"]["ok"] is True


class _FailingWarmupSTT(_FakeSTT):
    def transcribe_file(self, audio_path: Path) -> STTResult:
        if audio_path.name == "stt_warmup.wav":
            raise RuntimeError("warmup failed")
        return super().transcribe_file(audio_path)


def test_cycle_runner_startup_fail_fast_raises(tmp_path: Path):
    cfg = AppConfig()
    cfg.runtime.autowarm = True
    cfg.runtime.fail_fast_on_startup_error = True

    with pytest.raises(RuntimeError, match="Startup preload/warmup failed"):
        PrivaseeCycleRunner(
            cfg,
            image_source=_FakeImageSource(),
            stt_engine=_FailingWarmupSTT(),
            smart_path=_FakeSmartPath(),
            tts_output=_FakeTTS(),
            audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
        )


def test_cycle_runner_startup_non_fail_fast_continues(tmp_path: Path):
    cfg = AppConfig()
    cfg.runtime.autowarm = True
    cfg.runtime.fail_fast_on_startup_error = False

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=_FakeImageSource(),
        stt_engine=_FailingWarmupSTT(),
        smart_path=_FakeSmartPath(),
        tts_output=_FakeTTS(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
    )
    try:
        assert runner.startup_diagnostics["ok"] is False
        errors = runner.startup_diagnostics["errors"]
        assert errors
        assert "warm_stt" in str(errors[0])
    finally:
        runner.close()


def test_cycle_runner_init_failure_does_not_mask_error(monkeypatch):
    cfg = AppConfig()

    def _boom(_config):
        raise RuntimeError("image setup failed")

    monkeypatch.setattr(runtime_pipeline, "create_image_source", _boom)

    with pytest.raises(RuntimeError, match="image setup failed"):
        PrivaseeCycleRunner(cfg)


def test_cycle_runner_uses_vizcap_mode(tmp_path: Path):
    cfg = AppConfig()
    cfg.vlm.mode = "vizcap"

    image = _FakeImageSource()
    stt = _FakeSTT()
    tts = _FakeTTS()
    vizcap = _FakeVizCap()
    recorder = _FakeRecorder(tmp_path / "question.wav")

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=image,
        stt_engine=stt,
        vizcap_bridge=vizcap,
        tts_output=tts,
        audio_recorder=recorder,
    )
    result = runner.run_cycle()
    runner.close()

    assert result.success is True
    assert result.vlm_answer == "ViziCap answer for user question."
    assert result.metadata["vlm_backend"] == "vizcap"
    assert vizcap.calls
    last_hint, last_yolo, last_ocr = vizcap.calls[-1]
    assert last_hint == "what is in front of me"
    assert last_yolo is False
    assert last_ocr is False
    assert vizcap.closed is True


def test_cycle_runner_can_bypass_vizcap_uncertain_fallback(tmp_path: Path):
    cfg = AppConfig()
    cfg.vlm.mode = "vizcap"

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=_FakeImageSource(),
        stt_engine=_FakeSTT(),
        vizcap_bridge=_FakeVizCapFallback(),
        tts_output=_FakeTTS(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
    )
    result = runner.run_cycle(bypass_uncertain=True)
    runner.close()

    assert result.success is True
    assert result.vlm_answer == "Sentence 1: Describe the primary subject..."
    assert result.metadata["vizcap_fallback_applied"] is True
    assert result.metadata["vizcap_fallback_bypassed"] is False
    assert result.metadata["vizcap_fallback_candidate"] == "A person is near the doorway."
    assert result.metadata["vizcap_bypass_requested"] is True
    assert result.metadata["vizcap_bypass_mode"] == "raw"
    assert result.metadata["vizcap_bypass_source"] == "raw_caption"


def test_cycle_runner_uncertain_route_active_when_raw_mode_unchecked(tmp_path: Path):
    cfg = AppConfig()
    cfg.vlm.mode = "vizcap"

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=_FakeImageSource(),
        stt_engine=_FakeSTT(),
        vizcap_bridge=_FakeVizCapFallback(),
        tts_output=_FakeTTS(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
    )
    result = runner.run_cycle(bypass_uncertain=False)
    runner.close()

    assert result.success is True
    assert result.vlm_answer == "A person is near the doorway."
    assert result.metadata["vizcap_fallback_applied"] is True
    assert result.metadata["vizcap_bypass_requested"] is False
    assert result.metadata["vizcap_bypass_source"] == "fallback_candidate"


def test_cycle_runner_can_bypass_vizcap_uncertain_using_raw_caption(tmp_path: Path):
    cfg = AppConfig()
    cfg.vlm.mode = "vizcap"

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=_FakeImageSource(),
        stt_engine=_FakeSTT(),
        vizcap_bridge=_FakeVizCapFallbackNoCandidate(),
        tts_output=_FakeTTS(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
    )
    result = runner.run_cycle(bypass_uncertain=True)
    runner.close()

    assert result.success is True
    assert result.vlm_answer == "A dim indoor hallway with a doorway and wall-mounted sign."
    assert result.metadata["vizcap_fallback_applied"] is True
    assert result.metadata["vizcap_fallback_bypassed"] is False
    assert result.metadata["vizcap_bypass_requested"] is True
    assert result.metadata["vizcap_bypass_source"] == "raw_caption"


def test_cycle_runner_bypass_stays_active_across_repeated_cycles(tmp_path: Path):
    cfg = AppConfig()
    cfg.vlm.mode = "vizcap"
    cfg.runtime.preload_models = False
    cfg.runtime.autowarm = False

    vizcap = _FakeVizCapFallbackSequence()
    runner = PrivaseeCycleRunner(
        cfg,
        image_source=_FakeImageSource(),
        stt_engine=_FakeSTT(),
        vizcap_bridge=vizcap,
        tts_output=_FakeTTS(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
    )
    first = runner.run_cycle(bypass_uncertain=True)
    second = runner.run_cycle(bypass_uncertain=True)
    runner.close()

    assert first.vlm_answer == "Sentence 1: Describe the primary subject..."
    assert first.metadata["vizcap_bypass_source"] == "raw_caption"
    assert second.vlm_answer == "A corridor with a light source at the far end."
    assert second.metadata["vizcap_bypass_source"] == "raw_caption"
    assert second.metadata["vizcap_fallback_bypassed"] is False


def test_cycle_runner_bypass_uncertain_even_without_fallback_flag(tmp_path: Path):
    cfg = AppConfig()
    cfg.vlm.mode = "vizcap"

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=_FakeImageSource(),
        stt_engine=_FakeSTT(),
        vizcap_bridge=_FakeVizCapUncertainNoFallbackFlag(),
        tts_output=_FakeTTS(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
    )
    result = runner.run_cycle(bypass_uncertain=True)
    runner.close()

    assert result.success is True
    assert result.vlm_answer == "Sentence 1: Describe the primary subject..."
    assert result.metadata["vizcap_fallback_applied"] is False
    assert result.metadata["vizcap_bypass_triggered"] is True
    assert result.metadata["vizcap_fallback_bypassed"] is False
    assert result.metadata["vizcap_bypass_source"] == "raw_caption"


def test_cycle_runner_bypass_uncertain_passes_uncertain_raw_when_no_alternative(tmp_path: Path):
    cfg = AppConfig()
    cfg.vlm.mode = "vizcap"

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=_FakeImageSource(),
        stt_engine=_FakeSTT(),
        vizcap_bridge=_FakeVizCapUncertainMinimal(),
        tts_output=_FakeTTS(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
    )
    result = runner.run_cycle(bypass_uncertain=True)
    runner.close()

    assert result.success is True
    assert result.vlm_answer == "I cannot tell from this image."
    assert result.metadata["vizcap_fallback_applied"] is False
    assert result.metadata["vizcap_bypass_triggered"] is True
    assert result.metadata["vizcap_fallback_bypassed"] is False
    assert result.metadata["vizcap_bypass_source"] == "raw_caption"


def test_cycle_runner_uncertain_route_uses_generic_when_raw_mode_unchecked(tmp_path: Path):
    cfg = AppConfig()
    cfg.vlm.mode = "vizcap"

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=_FakeImageSource(),
        stt_engine=_FakeSTT(),
        vizcap_bridge=_FakeVizCapUncertainMinimal(),
        tts_output=_FakeTTS(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
    )
    result = runner.run_cycle(bypass_uncertain=False)
    runner.close()

    assert result.success is True
    assert (
        result.vlm_answer
        == "Unable to answer confidently from this view; try another angle or move closer."
    )
    assert result.metadata["vizcap_fallback_applied"] is False
    assert result.metadata["vizcap_bypass_requested"] is False
    assert result.metadata["vizcap_bypass_triggered"] is True
    assert result.metadata["vizcap_fallback_bypassed"] is True
    assert result.metadata["vizcap_bypass_source"] == "generic"


def test_cycle_runner_passes_vizcap_overrides(tmp_path: Path):
    cfg = AppConfig()
    cfg.vlm.mode = "vizcap"

    vizcap = _FakeVizCap()
    runner = PrivaseeCycleRunner(
        cfg,
        image_source=_FakeImageSource(),
        stt_engine=_FakeSTT(),
        vizcap_bridge=vizcap,
        tts_output=_FakeTTS(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
    )
    result = runner.run_cycle(vizcap_use_yolo=True, vizcap_use_ocr=True)
    runner.close()

    assert result.success is True
    _, yolo, ocr = vizcap.calls[-1]
    assert yolo is True
    assert ocr is True
    assert result.metadata["vizcap_use_yolo"] is True
    assert result.metadata["vizcap_use_ocr"] is True
