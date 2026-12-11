from __future__ import annotations

from pathlib import Path

import numpy as np

import apps.runtime.experiment1_runner as experiment1_runner_module
import apps.runtime.pipeline as runtime_pipeline
from apps.runtime.config import AppConfig
from apps.runtime.experiment1_runner import Experiment1CycleRunner
from apps.runtime.pipeline import PrivaseeCycleRunner
from apps.runtime.runtime_types import CaptureResult, QuestionAudioResult
from stt.types import STTResult


class _FakeImageSource:
    def capture(self, *, image_bytes=None, image_name=None):
        _ = image_bytes, image_name
        return CaptureResult(
            frame_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
            source="fake-image",
            image_name="fake.png",
        )

    def close(self) -> None:
        return None


class _FakeRecorder:
    def __init__(self, wav_path: Path) -> None:
        self._wav_path = wav_path

    def capture(self) -> QuestionAudioResult:
        self._wav_path.parent.mkdir(parents=True, exist_ok=True)
        self._wav_path.write_bytes(b"RIFF....WAVE")
        return QuestionAudioResult(wav_path=self._wav_path, duration_s=1.0)


class _FakeSTT:
    def transcribe_file(self, audio_path: Path) -> STTResult:
        return STTResult(
            text="what is this",
            backend="mock",
            audio_path=audio_path,
            latency_ms=5.0,
        )

    def close(self) -> None:
        return None


class _FakeTTS:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def speak(self, text: str, priority: int = 1) -> None:
        _ = priority
        self.calls.append(text)

    def close(self) -> None:
        return None


class _FactoryVizCap:
    instances: list["_FactoryVizCap"] = []

    def __init__(self, _config) -> None:
        self.closed = False
        self.instance_id = len(self.__class__.instances) + 1
        self.__class__.instances.append(self)

    def caption_frame(self, frame_rgb, transcript_hint=None, *, use_yolo=None, use_ocr=None):
        _ = frame_rgb, transcript_hint, use_yolo, use_ocr
        return {
            "caption": f"factory-answer-{self.instance_id}",
            "raw_caption": f"factory-answer-{self.instance_id}",
            "latency_ms": 10.0,
            "fallback_applied": False,
            "fallback_candidate": "",
        }

    def close(self) -> None:
        self.closed = True


class _FakeExperiment1WorkerClient:
    def __init__(self) -> None:
        self.close_calls = 0
        self.query_calls = 0

    def query(
        self, *, question: str, policy: str = "A", image_path=None, image_bytes=None, frame_rgb=None
    ):
        _ = question, policy, image_path, image_bytes, frame_rgb
        self.query_calls += 1
        return {
            "answer": "worker-answer",
            "vlm_latency_ms": 11.0,
            "yolo_latency_ms": 0.0,
            "ocr_latency_ms": 0.0,
            "siglip_latency_ms": 0.0,
            "total_pipeline_latency_ms": 12.0,
            "answering_mode": "direct",
            "yolo_objects": [],
            "ocr_text": "",
            "siglip_cues": [],
        }

    def close(self) -> None:
        self.close_calls += 1


def test_cycle_runner_rebuilds_vizcap_after_resource_release(monkeypatch, tmp_path: Path):
    _FactoryVizCap.instances.clear()
    monkeypatch.setattr(runtime_pipeline, "VizCapBridge", _FactoryVizCap)

    cfg = AppConfig()
    cfg.vlm.mode = "vizcap"
    cfg.runtime.preload_models = False
    cfg.runtime.autowarm = False

    runner = PrivaseeCycleRunner(
        cfg,
        image_source=_FakeImageSource(),
        stt_engine=_FakeSTT(),
        tts_output=_FakeTTS(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
    )
    assert len(_FactoryVizCap.instances) == 1

    runner.release_vlm_resources()
    assert _FactoryVizCap.instances[0].closed is True
    assert runner._vizcap is None

    result = runner.run_cycle()
    runner.close()

    assert result.success is True
    assert result.vlm_answer == "factory-answer-2"
    assert len(_FactoryVizCap.instances) == 2


def test_experiment1_runner_closes_worker_after_each_cycle(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        experiment1_runner_module, "Experiment1WorkerClient", _FakeExperiment1WorkerClient
    )

    runner = Experiment1CycleRunner(
        image_source=_FakeImageSource(),
        audio_recorder=_FakeRecorder(tmp_path / "question.wav"),
        stt_engine=_FakeSTT(),
        tts_output=_FakeTTS(),
    )

    first = runner.run_cycle(policy="A")
    second = runner.run_cycle(policy="D")
    worker = runner._worker
    runner.close()

    assert first.success is True
    assert second.success is True
    assert worker.query_calls == 2
    assert worker.close_calls >= 2
