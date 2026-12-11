from __future__ import annotations

import mimetypes
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from apps.runtime.config import AppConfig
from apps.runtime.experiment1_runner import Experiment1CycleRunner
from apps.runtime.pipeline import PrivaseeCycleRunner
from apps.runtime.raw_debug_route import can_use_raw_debug_route, run_raw_debug_cycle

VALID_BACKEND_MODES = {"privasee", "experiment1"}


def _parse_optional_float(
    raw: str | None, *, minimum: float | None = None, maximum: float | None = None
) -> float | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if value != value:  # NaN
        return None
    if minimum is not None and value < minimum:
        value = minimum
    if maximum is not None and value > maximum:
        value = maximum
    return value


WEB = Path(__file__).with_name("web")


def _guess_image_media_type(image_bytes: bytes, *, image_path: Path | None = None) -> str:
    path = image_path.expanduser().resolve() if image_path is not None else None
    if path is not None:
        guessed, _ = mimetypes.guess_type(str(path))
        if guessed and guessed.startswith("image/"):
            return guessed
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image_bytes[:6] in {b"GIF87a", b"GIF89a"}:
        return "image/gif"
    if image_bytes.startswith(b"BM"):
        return "image/bmp"
    if len(image_bytes) >= 12 and image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    if image_bytes.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    return "application/octet-stream"


def create_ui_app(config: AppConfig, *, runner: PrivaseeCycleRunner | None = None):
    try:
        from fastapi import FastAPI, File, Form, Query
        from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:  # pragma: no cover - dependency issue
        raise RuntimeError(
            "UI mode requires FastAPI and python-multipart. Install dependencies from requirements.txt."
        ) from exc

    owned_runner = runner is None
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        base_runner = runner or PrivaseeCycleRunner(config)
        app.state.runner = base_runner
        app.state.experiment1_runner = None
        app.state.last_preview_bytes = None
        app.state.last_preview_media_type = "application/octet-stream"
        try:
            yield
        finally:
            if app.state.experiment1_runner is not None:
                app.state.experiment1_runner.close()
            if owned_runner:
                base_runner.close()

    app = FastAPI(title="PrivaSee", lifespan=lifespan)
    app.mount("/assets", StaticFiles(directory=WEB), name="web")

    @app.get("/", response_class=HTMLResponse)
    async def home() -> str:
        return (WEB / "index.html").read_text(encoding="utf-8")

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        startup = app.state.runner.startup_diagnostics
        return {
            "status": "ok" if startup.get("ok", True) else "degraded",
            "startup_ok": bool(startup.get("ok", True)),
            "startup_errors": list(startup.get("errors", [])),
        }

    @app.get("/api/demo-images")
    async def demo_images() -> dict[str, object]:
        image_source = getattr(app.state.runner, "_image_source", None)
        list_images = getattr(image_source, "list_available_images", None)
        images: list[str] = []
        if callable(list_images):
            try:
                images = list(list_images())
            except Exception:
                images = []
        return {
            "image_source": str(config.image.source),
            "runtime_mode": str(config.vlm.mode),
            "mock_speech": config.audio.stt_backend == "mock",
            "record_seconds": config.audio.mic_duration_s,
            "images": images,
            "count": len(images),
            "vizcap_use_yolo_default": bool(config.vlm.vizcap_use_yolo),
            "vizcap_use_ocr_default": bool(config.vlm.vizcap_use_ocr),
        }

    @app.get("/api/demo-image-file")
    async def demo_image_file(name: str = Query(..., min_length=1)):
        image_source = getattr(app.state.runner, "_image_source", None)
        resolve_image_path = getattr(image_source, "resolve_image_path", None)
        if not callable(resolve_image_path):
            return JSONResponse(
                {"success": False, "error": "Demo image preview is unavailable in current source mode."},
                status_code=404,
            )
        try:
            path = resolve_image_path(name)
        except Exception:
            path = None
        if path is None:
            return JSONResponse({"success": False, "error": "Demo image not found."}, status_code=404)
        try:
            file_path = path.expanduser().resolve()
        except Exception:
            return JSONResponse(
                {"success": False, "error": "Demo image path is invalid."}, status_code=404
            )
        if not file_path.exists() or not file_path.is_file():
            return JSONResponse(
                {"success": False, "error": "Demo image file does not exist."}, status_code=404
            )
        return FileResponse(str(file_path), headers={"Cache-Control": "no-store"})

    @app.get("/api/last-image")
    async def last_image():
        data = getattr(app.state, "last_preview_bytes", None)
        if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
            return JSONResponse(
                {"success": False, "error": "No captured image preview available yet."}, status_code=404
            )
        media_type = str(getattr(app.state, "last_preview_media_type", "application/octet-stream"))
        return Response(
            content=bytes(data),
            media_type=media_type,
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/cycle")
    def run_cycle(
        image: bytes | None = File(default=None),
        demo_image: str | None = Form(default=None),
        source_mode: str | None = Form(default=None),
        backend_mode: str | None = Form(default=None),
        bypass_uncertain: str | None = Form(default=None),
        debug_temperature: str | None = Form(default=None),
        vizcap_use_yolo: str | None = Form(default=None),
        vizcap_use_ocr: str | None = Form(default=None),
        experiment1_policy: str | None = Form(default=None),
    ):
        mode = str(source_mode or "").strip().lower()
        backend_mode_text = str(backend_mode or "privasee").strip().lower()
        bypass_uncertain_bool = str(bypass_uncertain or "").strip().lower() in {"1", "true", "yes", "on"}
        debug_temperature_value = _parse_optional_float(debug_temperature, minimum=0.0, maximum=2.0)
        vizcap_use_yolo_bool = str(vizcap_use_yolo or "").strip().lower() in {"1", "true", "yes", "on"}
        vizcap_use_ocr_bool = str(vizcap_use_ocr or "").strip().lower() in {"1", "true", "yes", "on"}

        if backend_mode_text not in VALID_BACKEND_MODES:
            return JSONResponse(
                {"success": False, "error": "Unsupported backend mode."}, status_code=400
            )

        if mode not in {"", "manual", "smart-camera", "demo"}:
            return JSONResponse(
                {"success": False, "error": "Unsupported image source."}, status_code=400
            )
        if (
            mode
            and mode != config.image.source
            and not (mode == "manual" and config.image.source == "demo")
        ):
            return JSONResponse(
                {"success": False, "error": "Source unavailable in this session."}, status_code=400
            )
        if backend_mode_text == "experiment1" and config.vlm.mode == "simulate":
            return JSONResponse(
                {"success": False, "error": "Benchmark policies require hardware."}, status_code=400
            )
        if mode == "manual":
            if image is None:
                return JSONResponse(
                    {"success": False, "error": "Manual mode requires uploaded image."},
                    status_code=400,
                )
            image_bytes = image
            image_name = "uploaded_image"
        elif mode == "demo":
            image_bytes = None
            image_name = str(demo_image or "").strip() or None
        else:
            image_bytes = image
            image_name = "uploaded_image" if image else str(demo_image or "").strip() or None

        with lock:
            if backend_mode_text == "experiment1":
                base = app.state.runner
                base.release_vlm_resources()
                if app.state.experiment1_runner is None:
                    app.state.experiment1_runner = Experiment1CycleRunner(
                        image_source=base._image_source,
                        audio_recorder=base._audio_recorder,
                        stt_engine=base._stt_engine,
                        tts_output=getattr(base, "_tts", None),
                    )
                result = app.state.experiment1_runner.run_cycle(
                    image_bytes=image_bytes,
                    image_name=image_name,
                    policy=experiment1_policy or "A",
                )
            elif bypass_uncertain_bool and can_use_raw_debug_route(app.state.runner):
                result = run_raw_debug_cycle(
                    app.state.runner,
                    image_bytes=image_bytes,
                    image_name=image_name,
                    vizcap_use_yolo=vizcap_use_yolo_bool,
                    vizcap_use_ocr=vizcap_use_ocr_bool,
                    debug_temperature=debug_temperature_value,
                )
            else:
                result = app.state.runner.run_cycle(
                    image_bytes=image_bytes,
                    image_name=image_name,
                    bypass_uncertain=bypass_uncertain_bool,
                    vizcap_use_yolo=vizcap_use_yolo_bool,
                    vizcap_use_ocr=vizcap_use_ocr_bool,
                )

            preview_bytes: bytes | None = None
            preview_media_type = "application/octet-stream"
            image_path = result.image_path
            if image_path is not None:
                try:
                    resolved = Path(image_path).expanduser().resolve()
                    if resolved.exists() and resolved.is_file():
                        preview_bytes = resolved.read_bytes()
                        preview_media_type = _guess_image_media_type(preview_bytes, image_path=resolved)
                except Exception:
                    preview_bytes = None
            if preview_bytes is None and image_bytes is not None:
                preview_bytes = bytes(image_bytes)
                preview_media_type = _guess_image_media_type(preview_bytes)
            if preview_bytes and result.success:
                app.state.last_preview_bytes = preview_bytes
                app.state.last_preview_media_type = preview_media_type
            else:
                app.state.last_preview_bytes = None
                app.state.last_preview_media_type = "application/octet-stream"

            preview_available = bool(app.state.last_preview_bytes)
        payload = result.to_dict()
        # Absolute recording and image paths are local implementation details.
        payload.pop("audio_path", None)
        payload.pop("image_path", None)
        payload.setdefault("metadata", {})
        if isinstance(payload["metadata"], dict):
            payload["metadata"].pop("experiment1_image_path", None)
            payload["metadata"].setdefault("backend_mode", backend_mode_text)
        payload["backend_mode"] = backend_mode_text
        payload["ui_preview_available"] = preview_available
        return JSONResponse(payload)

    return app


def run_ui_server(config: AppConfig) -> int:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - dependency issue
        raise RuntimeError(
            "UI mode requires uvicorn. Install dependencies from requirements.txt."
        ) from exc

    app = create_ui_app(config)
    uvicorn.run(app, host=config.web.host, port=int(config.web.port), log_level="info")
    return 0
