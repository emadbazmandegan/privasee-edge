from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import apps.runtime.pipeline as runtime_pipeline
from apps.runtime.config import AppConfig
from apps.runtime.runtime_types import PipelineResult
from apps.runtime.web_app import create_ui_app
from stt.types import STTResult

fastapi = pytest.importorskip("fastapi")
_ = fastapi
from fastapi.testclient import TestClient  # noqa: E402


class _FakeRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[bytes | None, str | None, bool, bool | None, bool | None]] = []
        self.closed = False
        self.startup_diagnostics = {"ok": True, "errors": []}
        self._image_source = type(
            "_FakeImageSource",
            (),
            {"list_available_images": staticmethod(lambda: ["setA/img_0001.jpg", "setA/img_0002.jpg"])},
        )()

    def run_cycle(
        self,
        *,
        image_bytes: bytes | None = None,
        image_name: str | None = None,
        bypass_uncertain: bool = False,
        vizcap_use_yolo: bool | None = None,
        vizcap_use_ocr: bool | None = None,
    ) -> PipelineResult:
        self.calls.append((image_bytes, image_name, bypass_uncertain, vizcap_use_yolo, vizcap_use_ocr))
        return PipelineResult(
            success=True,
            capture_source="manual-upload",
            image_name=image_name or "",
            stt_text="what is this",
            vlm_prompt="User question (from speech): what is this\\n\\nAnswer.",
            vlm_answer="A test answer.",
            latency_ms={"total_ms": 10.0},
        )

    def close(self) -> None:
        self.closed = True


class _FakeRunnerWithImagePath(_FakeRunner):
    def __init__(self, image_path: Path) -> None:
        super().__init__()
        self._result_image_path = image_path

    def run_cycle(
        self,
        *,
        image_bytes: bytes | None = None,
        image_name: str | None = None,
        bypass_uncertain: bool = False,
        vizcap_use_yolo: bool | None = None,
        vizcap_use_ocr: bool | None = None,
    ) -> PipelineResult:
        _ = image_bytes, image_name, bypass_uncertain, vizcap_use_yolo, vizcap_use_ocr
        return PipelineResult(
            success=True,
            capture_source="demo-selected",
            image_name=self._result_image_path.name,
            image_path=self._result_image_path,
            stt_text="what is this",
            vlm_prompt="User question (from speech): what is this\\n\\nAnswer.",
            vlm_answer="A test answer.",
            latency_ms={"total_ms": 10.0},
        )


class _DebugRouteImageSource:
    def capture(self, *, image_bytes=None, image_name=None):
        _ = image_bytes, image_name
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        return SimpleNamespace(
            frame_rgb=frame, source="debug-image", image_name="debug.jpg", image_path=None
        )

    @staticmethod
    def list_available_images():
        return ["setA/debug.jpg"]

    @staticmethod
    def resolve_image_path(_name):
        return None


class _DebugRouteRecorder:
    def capture(self):
        return SimpleNamespace(wav_path=Path("/tmp/debug.wav"), duration_s=1.0)


class _DebugRouteSTT:
    def transcribe_file(self, audio_path: Path) -> STTResult:
        return STTResult(
            text="what is here",
            backend="mock",
            audio_path=audio_path,
            latency_ms=3.0,
        )


class _DebugRouteVizCap:
    def caption_frame(self, frame_rgb, transcript_hint=None, *, use_yolo=None, use_ocr=None):
        _ = frame_rgb, transcript_hint, use_yolo, use_ocr
        return {
            "caption": "I cannot tell from this image.",
            "raw_caption": "I cannot tell from this image.",
            "latency_ms": 14.0,
            "fallback_applied": True,
            "fallback_candidate": "A person near a doorway.",
            "prompt": "Debug vizcap prompt",
        }


class _DebugDirectVLM:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def ask(self, frame_rgb, prompt: str, *, temperature: float = 0.1) -> str:
        _ = frame_rgb, prompt
        self.calls.append(float(temperature))
        return "Direct debug answer."


class _DebugCaptioner:
    def __init__(self, direct_vlm: _DebugDirectVLM) -> None:
        self.smart = type("_DebugSmart", (), {"_vlm_model": direct_vlm})()


class _FakeRunnerDebugRawPath:
    def __init__(self) -> None:
        self.closed = False
        self.startup_diagnostics = {"ok": True, "errors": []}
        self.config = AppConfig()
        self.config.vlm.mode = "vizcap"
        self._image_source = _DebugRouteImageSource()
        self._audio_recorder = _DebugRouteRecorder()
        self._stt_engine = _DebugRouteSTT()
        self._vizcap = _DebugRouteVizCap()
        self._direct_vlm = _DebugDirectVLM()
        self._vizcap._captioner = _DebugCaptioner(self._direct_vlm)
        self._smart_path = None
        self._tts = None

    def _startup_snapshot(self) -> dict[str, object]:
        return {"ok": True}

    def run_cycle(self, **kwargs):
        _ = kwargs
        raise AssertionError("run_cycle should not be called in debug raw route mode")

    def close(self) -> None:
        self.closed = True


def test_ui_app_serves_home_and_cycle_endpoint():
    cfg = AppConfig()
    cfg.image.source = "demo"
    runner = _FakeRunner()
    app = create_ui_app(cfg, runner=runner)

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "<title>PrivaSee" in home.text
        assert client.get("/assets/app.js").status_code == 200
        assert client.get("/assets/style.css").status_code == 200

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["startup_ok"] is True
        demo = client.get("/api/demo-images")
        assert demo.status_code == 200
        demo_data = demo.json()
        assert demo_data["image_source"] == "demo"
        assert demo_data["count"] == 2
        assert demo_data["images"][0] == "setA/img_0001.jpg"
        assert demo_data["vizcap_use_yolo_default"] is False
        assert demo_data["vizcap_use_ocr_default"] is False

        manual_missing = client.post("/api/cycle", data={"source_mode": "manual"})
        assert manual_missing.status_code == 400
        assert manual_missing.json()["success"] is False

        demo_resp = client.post(
            "/api/cycle",
            data={"source_mode": "demo", "demo_image": "setA/img_0002.jpg"},
        )
        assert demo_resp.status_code == 200
        assert demo_resp.json()["success"] is True

        bypass_resp = client.post(
            "/api/cycle",
            data={
                "source_mode": "demo",
                "demo_image": "setA/img_0001.jpg",
                "bypass_uncertain": "1",
                "vizcap_use_yolo": "1",
                "vizcap_use_ocr": "0",
            },
        )
        assert bypass_resp.status_code == 200
        assert bypass_resp.json()["success"] is True

        png_bytes = io.BytesIO()
        arr = np.zeros((20, 20, 3), dtype=np.uint8)
        # simple synthetic payload, endpoint only forwards bytes
        png_bytes.write(arr.tobytes())
        png_bytes.seek(0)

        resp = client.post(
            "/api/cycle",
            data={"source_mode": "manual"},
            files={"image": ("demo.bin", png_bytes, "application/octet-stream")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["vlm_answer"] == "A test answer."

    assert runner.calls
    first_payload, first_name, first_bypass, first_yolo, first_ocr = runner.calls[0]
    assert first_payload is None
    assert first_name == "setA/img_0002.jpg"
    assert first_bypass is False
    assert first_yolo is False
    assert first_ocr is False
    bypass_payload, bypass_name, bypass_flag, bypass_yolo, bypass_ocr = runner.calls[1]
    assert bypass_payload is None
    assert bypass_name == "setA/img_0001.jpg"
    assert bypass_flag is True
    assert bypass_yolo is True
    assert bypass_ocr is False
    payload, name, bypass, yolo, ocr = runner.calls[-1]
    assert payload is not None
    assert name == "uploaded_image"
    assert bypass is False
    assert yolo is False
    assert ocr is False


def test_ui_app_serves_demo_preview_file(tmp_path: Path):
    cfg = AppConfig()
    cfg.image.source = "demo"
    preview_file = tmp_path / "sample.jpg"
    preview_file.write_bytes(b"jpeg-bytes")
    runner = _FakeRunner()
    runner._image_source = type(
        "_PreviewImageSource",
        (),
        {
            "list_available_images": staticmethod(lambda: ["setA/sample.jpg"]),
            "resolve_image_path": staticmethod(
                lambda name: preview_file if name == "setA/sample.jpg" else None
            ),
        },
    )()
    app = create_ui_app(cfg, runner=runner)

    with TestClient(app) as client:
        ok = client.get("/api/demo-image-file", params={"name": "setA/sample.jpg"})
        assert ok.status_code == 200
        assert ok.content == b"jpeg-bytes"

        missing = client.get("/api/demo-image-file", params={"name": "setA/does_not_exist.jpg"})
        assert missing.status_code == 404
        assert missing.json()["success"] is False


def test_ui_app_exposes_last_captured_image_from_cycle_result_path(tmp_path: Path):
    cfg = AppConfig()
    cfg.image.source = "demo"
    sample = tmp_path / "captured.jpg"
    sample_bytes = b"\xff\xd8\xffdemo-jpg"
    sample.write_bytes(sample_bytes)
    runner = _FakeRunnerWithImagePath(sample)
    app = create_ui_app(cfg, runner=runner)

    with TestClient(app) as client:
        before = client.get("/api/last-image")
        assert before.status_code == 404

        cycle = client.post(
            "/api/cycle", data={"source_mode": "demo", "demo_image": "setA/img_0001.jpg"}
        )
        assert cycle.status_code == 200
        payload = cycle.json()
        assert payload["success"] is True
        assert payload["ui_preview_available"] is True

        last = client.get("/api/last-image")
        assert last.status_code == 200
        assert last.content == sample_bytes
        assert last.headers["content-type"].startswith("image/jpeg")


def test_ui_app_exposes_last_captured_image_from_manual_upload_bytes():
    cfg = AppConfig()
    cfg.image.source = "demo"
    runner = _FakeRunner()
    app = create_ui_app(cfg, runner=runner)

    with TestClient(app) as client:
        png_blob = b"\x89PNG\r\n\x1a\nmanual-preview"
        cycle = client.post(
            "/api/cycle",
            data={"source_mode": "manual"},
            files={"image": ("manual.png", io.BytesIO(png_blob), "image/png")},
        )
        assert cycle.status_code == 200
        payload = cycle.json()
        assert payload["success"] is True
        assert payload["ui_preview_available"] is True

        last = client.get("/api/last-image")
        assert last.status_code == 200
        assert last.content == png_blob
        assert last.headers["content-type"].startswith("image/png")


def test_ui_startup_initializes_stt_engine_without_running_external_service(monkeypatch):
    created_backends: list[str] = []

    class _StartupImageSource:
        def capture(self, *, image_bytes=None, image_name=None):
            _ = image_bytes, image_name
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            return SimpleNamespace(
                frame_rgb=frame, source="test", image_name="test.jpg", image_path=None
            )

        def close(self) -> None:
            return None

    class _StartupRecorder:
        def __init__(self, _cfg) -> None:
            pass

        def capture(self):
            return SimpleNamespace(wav_path=Path("/tmp/unused.wav"), duration_s=1.0)

    class _StartupStt:
        def transcribe_file(self, _audio_path: Path):
            return SimpleNamespace(text="ok", backend="mock", latency_ms=1.0)

        def close(self) -> None:
            return None

    class _StartupSmartPath:
        def __init__(self, config) -> None:
            _ = config
            self.config = SimpleNamespace(simulate=True)

        def answer_visual_question(self, question: str, frame_rgb=None):
            _ = question, frame_rgb
            return SimpleNamespace(answer="ok", route="open", attempts=1)

        def close(self) -> None:
            return None

    def _fake_create_stt_engine(cfg):
        created_backends.append(str(cfg.backend))
        return _StartupStt()

    monkeypatch.setattr(runtime_pipeline, "create_image_source", lambda _cfg: _StartupImageSource())
    monkeypatch.setattr(runtime_pipeline, "QuestionAudioRecorder", _StartupRecorder)
    monkeypatch.setattr(runtime_pipeline, "create_stt_engine", _fake_create_stt_engine)
    monkeypatch.setattr(runtime_pipeline, "SmartPath", _StartupSmartPath)

    cfg = AppConfig()
    cfg.audio.stt_backend = "parakeet_onnx_asr"
    cfg.runtime.preload_models = False
    cfg.runtime.autowarm = False

    app = create_ui_app(cfg, runner=None)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["startup_ok"] is True

    assert created_backends == ["parakeet_onnx_asr"]


def test_ui_checkbox_activates_separate_debug_raw_route():
    cfg = AppConfig()
    cfg.image.source = "demo"
    runner = _FakeRunnerDebugRawPath()
    app = create_ui_app(cfg, runner=runner)

    with TestClient(app) as client:
        resp = client.post(
            "/api/cycle",
            data={
                "source_mode": "demo",
                "demo_image": "setA/debug.jpg",
                "bypass_uncertain": "1",
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["success"] is True
        assert payload["vlm_answer"] == "Direct debug answer."
        assert payload["metadata"]["debug_raw_route"] is True
        assert payload["metadata"]["debug_raw_source"] == "vizcap"
        assert payload["metadata"]["debug_raw_answer_source"] == "direct_probe"
        assert "vizcap_prompt" in payload["metadata"]
        assert "vlm_debug_probe_available" in payload["metadata"]


def test_ui_debug_mode_accepts_debug_temperature():
    cfg = AppConfig()
    cfg.image.source = "demo"
    runner = _FakeRunnerDebugRawPath()
    app = create_ui_app(cfg, runner=runner)

    with TestClient(app) as client:
        resp = client.post(
            "/api/cycle",
            data={
                "source_mode": "demo",
                "demo_image": "setA/debug.jpg",
                "bypass_uncertain": "1",
                "debug_temperature": "0.65",
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["success"] is True
        assert payload["metadata"]["debug_raw_route"] is True
        assert payload["metadata"]["debug_vlm_temperature_requested"] == 0.65
        assert payload["metadata"]["vlm_debug_temperature_requested"] == 0.65
        assert payload["metadata"]["vlm_debug_temperature_applied"] is True
        assert runner._direct_vlm.calls
        assert runner._direct_vlm.calls[-1] == 0.65
