from __future__ import annotations

import inspect
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from apps.runtime.prompting import build_vlm_prompt
from apps.runtime.runtime_types import PipelineResult


def _normalize_text(value: object) -> str:
    return " ".join(str(value or "").strip().split())


def _normalize_debug_temperature(value: object | None) -> float | None:
    if value is None:
        return None
    try:
        temp = float(value)
    except (TypeError, ValueError):
        return None
    if temp != temp:  # NaN
        return None
    if temp < 0.0:
        return 0.0
    if temp > 2.0:
        return 2.0
    return temp


def _extract_vizcap_hint(prompt: str, question_prefix: str) -> str:
    hint = str(prompt or "").strip()
    prefix = str(question_prefix or "").strip()
    if prefix and hint.startswith(prefix):
        hint = hint[len(prefix) :].strip()
        hint = hint.splitlines()[0].strip() if hint else ""
    return hint


def _build_direct_debug_prompt(transcript: str) -> str:
    q = _normalize_text(transcript)
    if not q:
        q = "unknown question"
    return (
        "Answer the visual question using only what is visible in the image.\n"
        "Respond with one short concrete sentence.\n"
        f"Question: {q}"
    )


def _resolve_direct_vlm_probe_target(runner: Any) -> tuple[Any | None, str]:
    vizcap = getattr(runner, "_vizcap", None)
    if vizcap is not None:
        captioner = getattr(vizcap, "_captioner", None)
        smart = getattr(captioner, "smart", None)
        vlm_model = getattr(smart, "_vlm_model", None)
        if vlm_model is not None:
            return vlm_model, "vizcap_internal_direct"
    smart_path = getattr(runner, "_smart_path", None)
    if smart_path is not None:
        vlm_model = getattr(smart_path, "_vlm_model", None)
        if vlm_model is not None:
            return vlm_model, "smart_path_direct"
    return None, "none"


def _supports_temperature(vlm_model: Any) -> bool:
    ask = getattr(vlm_model, "ask", None)
    if not callable(ask):
        return False
    try:
        sig = inspect.signature(ask)
    except (TypeError, ValueError):
        return False
    if "temperature" in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _ask_model(
    vlm_model: Any,
    frame_rgb,
    prompt: str,
    *,
    debug_temperature: float | None,
) -> tuple[str, bool]:
    ask = getattr(vlm_model, "ask")
    if debug_temperature is not None and _supports_temperature(vlm_model):
        answer = ask(frame_rgb, prompt, temperature=debug_temperature)
        return str(answer).strip(), True
    answer = ask(frame_rgb, prompt)
    return str(answer).strip(), False


def _probe_direct_vlm(
    runner: Any,
    frame_rgb,
    transcript: str,
    *,
    debug_temperature: float | None = None,
) -> dict[str, object]:
    normalized_temp = _normalize_debug_temperature(debug_temperature)
    probe_prompt = _build_direct_debug_prompt(transcript)
    probe = {
        "vlm_debug_probe_available": False,
        "vlm_debug_probe_backend": "none",
        "vlm_debug_probe_prompt": probe_prompt,
        "vlm_debug_probe_answer": "",
        "vlm_debug_probe_latency_ms": None,
        "vlm_debug_probe_uncertain": False,
        "vlm_debug_probe_error": "",
        "vlm_debug_temperature_requested": normalized_temp,
        "vlm_debug_temperature_applied": False,
    }
    vlm_model, backend = _resolve_direct_vlm_probe_target(runner)
    if vlm_model is None:
        probe["vlm_debug_probe_error"] = "direct VLM probe unavailable"
        return probe
    t0 = perf_counter()
    try:
        answer, temp_applied = _ask_model(
            vlm_model,
            frame_rgb,
            probe_prompt,
            debug_temperature=normalized_temp,
        )
        probe["vlm_debug_probe_available"] = True
        probe["vlm_debug_probe_backend"] = backend
        probe["vlm_debug_probe_answer"] = answer
        probe["vlm_debug_probe_latency_ms"] = (perf_counter() - t0) * 1000.0
        probe["vlm_debug_probe_uncertain"] = "cannot tell" in answer.lower()
        probe["vlm_debug_temperature_applied"] = bool(temp_applied)
        return probe
    except Exception as exc:
        probe["vlm_debug_probe_error"] = str(exc)
        probe["vlm_debug_probe_latency_ms"] = (perf_counter() - t0) * 1000.0
        return probe
    finally:
        clear_context = getattr(getattr(vlm_model, "_vlm", None), "clear_context", None)
        if callable(clear_context):
            try:
                clear_context()
            except Exception:
                pass


def can_use_raw_debug_route(runner: object) -> bool:
    required_attrs = ("_image_source", "_audio_recorder", "_stt_engine")
    for attr in required_attrs:
        if not hasattr(runner, attr):
            return False
    image_capture = getattr(getattr(runner, "_image_source", None), "capture", None)
    audio_capture = getattr(getattr(runner, "_audio_recorder", None), "capture", None)
    stt_transcribe = getattr(getattr(runner, "_stt_engine", None), "transcribe_file", None)
    if not callable(image_capture) or not callable(audio_capture) or not callable(stt_transcribe):
        return False
    if getattr(runner, "_vizcap", None) is not None:
        return callable(getattr(runner._vizcap, "caption_frame", None))
    if getattr(runner, "_smart_path", None) is not None:
        return True
    return False


def _ask_vlm_raw(
    runner: Any,
    frame_rgb,
    prompt: str,
    *,
    vizcap_use_yolo: bool | None = None,
    vizcap_use_ocr: bool | None = None,
    debug_temperature: float | None = None,
) -> tuple[str, float, str, str, int, dict[str, object]]:
    t0 = perf_counter()
    normalized_temp = _normalize_debug_temperature(debug_temperature)
    vizcap = getattr(runner, "_vizcap", None)
    if vizcap is not None:
        question_prefix = str(
            getattr(runner.config.vlm, "question_prefix", "User question (from speech):")
        )
        hint = _extract_vizcap_hint(prompt, question_prefix)
        use_yolo = (
            bool(runner.config.vlm.vizcap_use_yolo) if vizcap_use_yolo is None else bool(vizcap_use_yolo)
        )
        use_ocr = (
            bool(runner.config.vlm.vizcap_use_ocr) if vizcap_use_ocr is None else bool(vizcap_use_ocr)
        )
        payload = vizcap.caption_frame(
            frame_rgb=frame_rgb,
            transcript_hint=hint,
            use_yolo=use_yolo,
            use_ocr=use_ocr,
        )
        vizcap_raw_answer = (
            str(payload.get("raw_caption", "")).strip() or str(payload.get("caption", "")).strip()
        )
        raw_answer = vizcap_raw_answer
        latency_ms = float(payload.get("latency_ms", (perf_counter() - t0) * 1000.0))
        probe_meta = _probe_direct_vlm(
            runner,
            frame_rgb,
            hint,
            debug_temperature=normalized_temp,
        )
        probe_answer = str(probe_meta.get("vlm_debug_probe_answer", "")).strip()
        if bool(probe_meta.get("vlm_debug_probe_available")) and probe_answer:
            # Prefer direct underlying VLM output for debug mode (no VizCap policy wrapper).
            raw_answer = probe_answer
            debug_answer_source = "direct_probe"
        else:
            debug_answer_source = "vizcap_raw"
        meta = {
            "debug_raw_route": True,
            "debug_raw_source": "vizcap",
            "debug_raw_answer_source": debug_answer_source,
            "vizcap_request_hint": hint,
            "vizcap_use_yolo": use_yolo,
            "vizcap_use_ocr": use_ocr,
            "vizcap_caption": str(payload.get("caption", "")),
            "vizcap_raw_caption": str(payload.get("raw_caption", "")),
            "vizcap_prompt": str(payload.get("prompt", "")),
            "vizcap_fallback_applied": bool(payload.get("fallback_applied", False)),
            "vizcap_fallback_candidate": str(payload.get("fallback_candidate", "")),
            "vizcap_payload_keys": sorted(payload.keys()),
            "debug_vlm_temperature_requested": normalized_temp,
        }
        meta.update(probe_meta)
        meta["vlm_debug_probe_matches_returned"] = (
            _normalize_text(probe_answer).lower() == _normalize_text(raw_answer).lower()
            if probe_answer
            else False
        )
        return raw_answer, latency_ms, "vizcap_raw_debug", "open", 1, meta

    smart_path = getattr(runner, "_smart_path", None)
    if smart_path is None:
        raise RuntimeError("Raw debug route unavailable: no VLM backend attached.")

    if bool(getattr(smart_path.config, "simulate", True)):
        qa = smart_path.answer_visual_question(prompt, frame_rgb=frame_rgb)
        raw_answer = str(getattr(qa, "answer", "")).strip()
        latency_ms = (perf_counter() - t0) * 1000.0
        route = str(getattr(qa, "route", "open"))
        attempts = int(getattr(qa, "attempts", 1))
        meta = {
            "debug_raw_route": True,
            "debug_raw_source": "smart_path_simulate",
            "debug_raw_answer_source": "smart_path_simulate",
        }
        probe_meta = _probe_direct_vlm(
            runner,
            frame_rgb,
            prompt,
            debug_temperature=normalized_temp,
        )
        probe_answer = str(probe_meta.get("vlm_debug_probe_answer", "")).strip()
        meta.update(probe_meta)
        meta["vlm_debug_probe_matches_returned"] = (
            _normalize_text(probe_answer).lower() == _normalize_text(raw_answer).lower()
            if probe_answer
            else False
        )
        return raw_answer, latency_ms, "smart_path_simulate_raw_debug", route, attempts, meta

    ensure_models = getattr(smart_path, "_ensure_hardware_models", None)
    if callable(ensure_models):
        ensure_models()
    vlm_model = getattr(smart_path, "_vlm_model", None)
    raw_answer = ""
    backend = "vlm_direct_raw_debug"
    route = "open"
    attempts = 1
    model_temp_applied = False
    if vlm_model is not None:
        raw_answer, model_temp_applied = _ask_model(
            vlm_model,
            frame_rgb,
            prompt,
            debug_temperature=normalized_temp,
        )
        clear_context = getattr(getattr(vlm_model, "_vlm", None), "clear_context", None)
        if callable(clear_context):
            clear_context()
    if not raw_answer:
        qa = smart_path.answer_visual_question(prompt, frame_rgb=frame_rgb)
        raw_answer = str(getattr(qa, "answer", "")).strip()
        route = str(getattr(qa, "route", "open"))
        attempts = int(getattr(qa, "attempts", 1))
        backend = "smart_path_fallback_raw_debug"
    latency_ms = (perf_counter() - t0) * 1000.0
    meta = {
        "debug_raw_route": True,
        "debug_raw_source": "smart_path_hardware",
        "debug_raw_answer_source": "smart_path_hardware",
        "debug_vlm_temperature_requested": normalized_temp,
        "debug_vlm_temperature_applied": bool(model_temp_applied),
    }
    probe_meta = _probe_direct_vlm(
        runner,
        frame_rgb,
        prompt,
        debug_temperature=normalized_temp,
    )
    probe_answer = str(probe_meta.get("vlm_debug_probe_answer", "")).strip()
    meta.update(probe_meta)
    meta["vlm_debug_probe_matches_returned"] = (
        _normalize_text(probe_answer).lower() == _normalize_text(raw_answer).lower()
        if probe_answer
        else False
    )
    return raw_answer, latency_ms, backend, route, attempts, meta


def run_raw_debug_cycle(
    runner: Any,
    *,
    image_bytes: bytes | None = None,
    image_name: str | None = None,
    vizcap_use_yolo: bool | None = None,
    vizcap_use_ocr: bool | None = None,
    debug_temperature: float | None = None,
) -> PipelineResult:
    started = datetime.now(UTC)
    t_all = perf_counter()
    latencies: dict[str, float] = {}
    capture_source = ""
    capture_name = ""
    capture_path = None
    audio_path = None
    transcript = ""
    vlm_prompt = ""
    answer = ""
    metadata: dict[str, object] = {"debug_raw_route": True}

    try:
        t_capture = perf_counter()
        capture = runner._image_source.capture(image_bytes=image_bytes, image_name=image_name)
        latencies["capture_image_ms"] = (perf_counter() - t_capture) * 1000.0
        capture_source = getattr(capture, "source", "") or ""
        capture_name = getattr(capture, "image_name", "") or ""
        capture_path = getattr(capture, "image_path", None)

        t_audio = perf_counter()
        audio = runner._audio_recorder.capture()
        latencies["capture_audio_ms"] = (perf_counter() - t_audio) * 1000.0
        audio_path = getattr(audio, "wav_path", None)

        stt_result = runner._stt_engine.transcribe_file(audio_path)
        transcript = _normalize_text(getattr(stt_result, "text", ""))
        latencies["stt_ms"] = float(getattr(stt_result, "latency_ms", 0.0))
        metadata["stt_backend"] = str(getattr(stt_result, "backend", "unknown"))

        vlm_prompt = build_vlm_prompt(
            transcript,
            base_prompt_template=runner.config.vlm.base_prompt_template,
            question_prefix=runner.config.vlm.question_prefix,
        )
        raw_answer, vlm_ms, backend, route, attempts, vlm_meta = _ask_vlm_raw(
            runner,
            capture.frame_rgb,
            vlm_prompt,
            vizcap_use_yolo=vizcap_use_yolo,
            vizcap_use_ocr=vizcap_use_ocr,
            debug_temperature=debug_temperature,
        )
        answer = raw_answer
        latencies["vlm_ms"] = float(vlm_ms)
        metadata["vlm_backend"] = backend
        metadata["vlm_route"] = route
        metadata["vlm_attempts"] = int(attempts)
        metadata.update(vlm_meta)
        metadata["debug_raw_answer_empty"] = not bool(str(answer).strip())
        metadata["startup_ok"] = bool(getattr(runner, "startup_diagnostics", {}).get("ok", True))
        startup_snapshot = getattr(runner, "_startup_snapshot", None)
        if callable(startup_snapshot):
            metadata["startup"] = startup_snapshot()

        tts = getattr(runner, "_tts", None)
        if tts is not None:
            t_tts = perf_counter()
            tts.speak(answer, priority=1)
            latencies["tts_enqueue_ms"] = (perf_counter() - t_tts) * 1000.0

        latencies["total_ms"] = (perf_counter() - t_all) * 1000.0
        finished = datetime.now(UTC)
        return PipelineResult(
            success=True,
            capture_source=capture_source,
            image_name=capture_name,
            image_path=capture_path,
            audio_path=audio_path,
            stt_text=transcript,
            vlm_prompt=vlm_prompt,
            vlm_answer=answer,
            latency_ms=latencies,
            metadata=metadata,
            started_at=started,
            finished_at=finished,
        )
    except Exception as exc:
        latencies["total_ms"] = (perf_counter() - t_all) * 1000.0
        finished = datetime.now(UTC)
        return PipelineResult(
            success=False,
            capture_source=capture_source,
            image_name=capture_name,
            image_path=capture_path,
            audio_path=audio_path,
            stt_text=transcript,
            vlm_prompt=vlm_prompt,
            vlm_answer=answer,
            error=str(exc),
            latency_ms=latencies,
            metadata=metadata,
            started_at=started,
            finished_at=finished,
        )
