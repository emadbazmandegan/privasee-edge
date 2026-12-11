from __future__ import annotations

import re
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np

from apps.runtime.audio_question import DemoQuestion, QuestionAudioRecorder, make_silent_clip
from apps.runtime.config import AppConfig, ensure_python_paths
from apps.runtime.image_source import ImageSource, create_image_source
from apps.runtime.prompting import build_vlm_prompt
from apps.runtime.runtime_types import PipelineResult, QuestionAudioResult

ensure_python_paths()
from audio.tts_output import TTSOutput  # noqa: E402
from pipeline.smart_path import SmartPath, SmartPathConfig  # noqa: E402

from stt.factory import create_stt_engine  # noqa: E402
from stt.types import STTEngineConfig  # noqa: E402
from stt.vizcap_bridge import VizCapBridge, VizCapBridgeConfig  # noqa: E402

VQA_UNCERTAIN_SENTENCE = "I cannot tell from this image."
QUALITY_ISSUE_SENTENCE = "Quality issues are too severe to recognize visual content."
NO_CONFIDENT_ANSWER_SENTENCE = "I could not generate an answer."
META_PREFIX_RE = re.compile(r"^\s*(describe\s+(this\s+)?image\s*:\s*)+", flags=re.IGNORECASE)
SENTENCE_PREFIX_RE = re.compile(r"^\s*sentence\s*[12]\s*:\s*", flags=re.IGNORECASE)
INSTRUCTION_ECHO_RE = re.compile(
    r"(sentence\s*1|sentence\s*2|describe the primary subject|provide a precise|do not use filler|do not repeat instructions)",
    flags=re.IGNORECASE,
)


class STTEngineLike(Protocol):
    def transcribe_file(self, audio_path: Path): ...

    def close(self) -> None: ...


class TTSEngineLike(Protocol):
    def speak(self, text: str, priority: int = 1) -> None: ...

    def close(self) -> None: ...


class SmartPathLike(Protocol):
    config: object

    def answer_visual_question(self, question: str, frame_rgb=None): ...

    def close(self) -> None: ...


class VizCapLike(Protocol):
    def caption_frame(
        self,
        frame_rgb: np.ndarray,
        transcript_hint: str | None = None,
        *,
        use_yolo: bool | None = None,
        use_ocr: bool | None = None,
    ) -> dict[str, object]: ...

    def close(self) -> None: ...


class AudioRecorderLike(Protocol):
    def capture(self) -> QuestionAudioResult: ...


@dataclass
class _VLMAnswer:
    answer: str
    latency_ms: float
    route: str
    attempts: int
    backend: str
    metadata: dict[str, object] | None = None


def _normalize_text(value: object) -> str:
    return " ".join(str(value or "").strip().split())


def _clean_bypass_candidate(text: object) -> str:
    normalized = _normalize_text(text)
    if not normalized:
        return ""
    cleaned = META_PREFIX_RE.sub("", normalized)
    cleaned = SENTENCE_PREFIX_RE.sub("", cleaned)
    return _normalize_text(cleaned)


def _is_uncertain_text(text: object) -> bool:
    normalized = _normalize_text(text).lower()
    if not normalized:
        return False
    if normalized in {
        VQA_UNCERTAIN_SENTENCE.lower(),
        QUALITY_ISSUE_SENTENCE.lower(),
    }:
        return True
    uncertain_markers = (
        "cannot tell",
        "can't tell",
        "unable to tell",
        "cannot determine",
        "can't determine",
        "unable to determine",
        "not enough visual information",
        "too severe to recognize",
    )
    return any(marker in normalized for marker in uncertain_markers)


def _is_instruction_echo(text: object) -> bool:
    normalized = _normalize_text(text)
    if not normalized:
        return False
    return bool(INSTRUCTION_ECHO_RE.search(normalized))


def _is_usable_bypass_candidate(text: object) -> bool:
    normalized = _normalize_text(text)
    if not normalized:
        return False
    if _is_uncertain_text(normalized):
        return False
    if _is_instruction_echo(normalized):
        return False
    return True


class PrivaseeCycleRunner:
    def __init__(
        self,
        config: AppConfig,
        *,
        image_source: ImageSource | None = None,
        stt_engine: STTEngineLike | None = None,
        smart_path: SmartPathLike | None = None,
        vizcap_bridge: VizCapLike | None = None,
        tts_output: TTSEngineLike | None = None,
        audio_recorder: AudioRecorderLike | None = None,
    ) -> None:
        self.config = config
        self._closed = False
        self.startup_diagnostics: dict[str, object] = {
            "preload_enabled": bool(config.runtime.preload_models),
            "autowarm_enabled": bool(config.runtime.autowarm),
            "steps": {},
            "ok": True,
            "errors": [],
        }

        try:
            self._image_source = image_source or create_image_source(config.image)
            self._audio_recorder = audio_recorder or (
                DemoQuestion()
                if config.audio.stt_backend == "mock"
                else QuestionAudioRecorder(config.audio)
            )
            self._stt_engine = stt_engine or create_stt_engine(
                STTEngineConfig(
                    backend=config.audio.stt_backend,
                    model_path=config.audio.stt_model_path,
                    language=config.audio.stt_language,
                    use_vad=bool(config.audio.stt_use_vad),
                )
            )
            self._vlm_mode = str(config.vlm.mode).strip().lower()
            if self._vlm_mode == "vizcap":
                self._smart_path = None
                self._vizcap_factory_config: VizCapBridgeConfig | None = None
                if vizcap_bridge is not None:
                    self._vizcap = vizcap_bridge
                else:
                    if config.vlm.vlm_hef_path is None:
                        raise ValueError(
                            "ViziCap mode requires --vlm-hef-path (or default VLM HEF path)."
                        )
                    self._vizcap_factory_config = VizCapBridgeConfig(
                        hef_path=config.vlm.vlm_hef_path,
                        fallback_mode=config.vlm.vizcap_fallback_mode,
                        use_yolo=bool(config.vlm.vizcap_use_yolo),
                        use_ocr=bool(config.vlm.vizcap_use_ocr),
                    )
                    self._vizcap = VizCapBridge(self._vizcap_factory_config)
            else:
                self._vizcap = None
                self._vizcap_factory_config = None
                self._smart_path = smart_path or SmartPath(
                    config=SmartPathConfig(
                        simulate=(self._vlm_mode == "simulate"),
                        hef_dir=config.vlm.hef_dir,
                        vlm_hef_path=config.vlm.vlm_hef_path,
                        faces_dir=config.vlm.faces_dir,
                        media_path=None,
                        media_frame_step=1,
                        loop_video=False,
                        qa_profile=config.vlm.qa_profile,
                        prompt_version=6,
                        force_route=config.vlm.force_route,
                        context_enrichment="none",
                    )
                )
            if tts_output is not None:
                self._tts = tts_output
            elif config.tts.enabled:
                self._tts = TTSOutput(
                    backend=config.tts.backend,
                    voice=config.tts.voice,
                    model_path=config.tts.model_path,
                    piper_binary=config.tts.piper_binary,
                    playback_binary=config.tts.playback_binary,
                    playback_device=config.tts.speaker_device,
                )
            else:
                self._tts = None

            self._bootstrap_startup()
            errors = self.startup_diagnostics.get("errors", [])
            if errors and bool(config.runtime.fail_fast_on_startup_error):
                err_summary = "; ".join(str(e) for e in errors)
                raise RuntimeError(f"Startup preload/warmup failed: {err_summary}")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tts = getattr(self, "_tts", None)
        if tts is not None:
            drain = getattr(tts, "drain", None)
            if callable(drain):
                try:
                    drain(timeout_s=float(self.config.runtime.shutdown_drain_timeout_s))
                except Exception:
                    pass
        close_items = [
            getattr(self, "_tts", None),
            getattr(self, "_stt_engine", None),
            getattr(self, "_vizcap", None),
            getattr(self, "_smart_path", None),
            getattr(self, "_image_source", None),
            getattr(self, "_audio_recorder", None),
        ]
        for item in close_items:
            if item is None:
                continue
            close = getattr(item, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def _startup_snapshot(self) -> dict[str, object]:
        return deepcopy(self.startup_diagnostics)

    def ensure_vlm_ready(self) -> None:
        if self._vlm_mode == "vizcap":
            if getattr(self, "_vizcap", None) is None:
                cfg = getattr(self, "_vizcap_factory_config", None)
                if cfg is None:
                    raise RuntimeError(
                        "ViziCap bridge was provided externally and cannot be rebuilt automatically."
                    )
                self._vizcap = VizCapBridge(cfg)
            return

        smart_path = getattr(self, "_smart_path", None)
        if smart_path is None:
            return
        ensure_models = getattr(smart_path, "_ensure_hardware_models", None)
        if callable(ensure_models) and not bool(getattr(smart_path.config, "simulate", True)):
            ensure_models()

    def release_vlm_resources(self) -> None:
        if self._vlm_mode == "vizcap":
            vizcap = getattr(self, "_vizcap", None)
            if vizcap is None:
                return
            close = getattr(vizcap, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            if getattr(self, "_vizcap_factory_config", None) is not None:
                self._vizcap = None
            return

        smart_path = getattr(self, "_smart_path", None)
        close = getattr(smart_path, "close", None) if smart_path is not None else None
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _rebuild_vizcap(self) -> None:
        cfg = getattr(self, "_vizcap_factory_config", None)
        if cfg is None:
            raise RuntimeError(
                "ViziCap bridge is externally provided and cannot be rebuilt automatically."
            )
        old = getattr(self, "_vizcap", None)
        if old is not None:
            close = getattr(old, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        self._vizcap = VizCapBridge(cfg)

    def _bootstrap_startup(self) -> None:
        if bool(self.config.runtime.preload_models):
            self._run_startup_step("preload_models", self._preload_models)
        if bool(self.config.runtime.autowarm):
            self._run_startup_step("warm_stt", self._warm_stt)
            self._run_startup_step("warm_vlm", self._warm_vlm)
            if self._tts is not None:
                self._run_startup_step("warm_tts", self._warm_tts)

    def _run_startup_step(self, name: str, fn) -> None:
        t0 = perf_counter()
        try:
            fn()
            self.startup_diagnostics["steps"][name] = {
                "ok": True,
                "latency_ms": (perf_counter() - t0) * 1000.0,
            }
        except Exception as exc:
            self.startup_diagnostics["ok"] = False
            self.startup_diagnostics["errors"].append(f"{name}: {exc}")
            self.startup_diagnostics["steps"][name] = {
                "ok": False,
                "latency_ms": (perf_counter() - t0) * 1000.0,
                "error": str(exc),
            }

    def _preload_models(self) -> None:
        if getattr(self, "_vizcap", None) is not None:
            return
        ensure_models = getattr(self._smart_path, "_ensure_hardware_models", None)
        if callable(ensure_models) and not bool(getattr(self._smart_path.config, "simulate", True)):
            ensure_models()

    def _warm_stt(self) -> None:
        with tempfile.TemporaryDirectory(prefix="privasee-warmup-") as folder:
            wav_path = Path(folder) / "stt_warmup.wav"
            make_silent_clip(wav_path)
            self._stt_engine.transcribe_file(wav_path)

    def _warm_vlm(self) -> None:
        self.ensure_vlm_ready()
        width = int(getattr(self.config.image, "smart_camera_width", 640))
        height = int(getattr(self.config.image, "smart_camera_height", 640))
        frame = np.zeros((max(64, height), max(64, width), 3), dtype=np.uint8)
        warm_prompt = build_vlm_prompt(
            "warmup",
            base_prompt_template=self.config.vlm.base_prompt_template,
            question_prefix=self.config.vlm.question_prefix,
        )
        self._ask_vlm(frame, warm_prompt)

    def _warm_tts(self) -> None:
        if self._tts is None:
            return
        warmup = getattr(self._tts, "warmup", None)
        if callable(warmup):
            warmup()

    def run_cycle(
        self,
        *,
        image_bytes: bytes | None = None,
        image_name: str | None = None,
        bypass_uncertain: bool = False,
        vizcap_use_yolo: bool | None = None,
        vizcap_use_ocr: bool | None = None,
    ) -> PipelineResult:
        started = datetime.now(UTC)
        t_all = perf_counter()
        latencies: dict[str, float] = {}
        capture_source = ""
        capture_name = ""
        capture_path: Path | None = None
        audio_path: Path | None = None
        transcript = ""
        vlm_prompt = ""
        answer = ""
        metadata: dict[str, object] = {}

        try:
            t_capture = perf_counter()
            capture = self._image_source.capture(image_bytes=image_bytes, image_name=image_name)
            latencies["capture_image_ms"] = (perf_counter() - t_capture) * 1000.0
            capture_source = capture.source
            capture_name = capture.image_name or ""
            capture_path = capture.image_path

            t_audio = perf_counter()
            audio = self._audio_recorder.capture()
            latencies["capture_audio_ms"] = (perf_counter() - t_audio) * 1000.0
            audio_path = audio.wav_path

            stt_result = self._stt_engine.transcribe_file(audio.wav_path)
            transcript = " ".join(str(stt_result.text or "").strip().split())
            latencies["stt_ms"] = float(stt_result.latency_ms)
            metadata["stt_backend"] = str(stt_result.backend)

            vlm_prompt = build_vlm_prompt(
                transcript,
                base_prompt_template=self.config.vlm.base_prompt_template,
                question_prefix=self.config.vlm.question_prefix,
            )
            vlm_answer = self._ask_vlm(
                capture.frame_rgb,
                vlm_prompt,
                bypass_uncertain=bool(bypass_uncertain),
                vizcap_use_yolo=vizcap_use_yolo,
                vizcap_use_ocr=vizcap_use_ocr,
            )
            answer = vlm_answer.answer
            latencies["vlm_ms"] = vlm_answer.latency_ms
            metadata["vlm_backend"] = vlm_answer.backend
            metadata["vlm_route"] = vlm_answer.route
            metadata["vlm_attempts"] = vlm_answer.attempts
            if vlm_answer.metadata:
                metadata.update(vlm_answer.metadata)
            metadata["startup_ok"] = bool(self.startup_diagnostics.get("ok", True))
            metadata["startup"] = self._startup_snapshot()

            if self._tts is not None:
                t_tts = perf_counter()
                self._tts.speak(answer, priority=1)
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

    def _ask_vlm(
        self,
        frame_rgb,
        prompt: str,
        *,
        bypass_uncertain: bool = False,
        vizcap_use_yolo: bool | None = None,
        vizcap_use_ocr: bool | None = None,
    ) -> _VLMAnswer:
        t0 = perf_counter()
        self.ensure_vlm_ready()
        vizcap = getattr(self, "_vizcap", None)
        if vizcap is not None:
            hint = str(prompt or "").strip()
            prefix = str(
                getattr(self.config.vlm, "question_prefix", "User question (from speech):")
            ).strip()
            if prefix and hint.startswith(prefix):
                hint = hint[len(prefix) :].strip()
                hint = hint.splitlines()[0].strip() if hint else ""
            recovered = False
            use_yolo = (
                bool(self.config.vlm.vizcap_use_yolo)
                if vizcap_use_yolo is None
                else bool(vizcap_use_yolo)
            )
            use_ocr = (
                bool(self.config.vlm.vizcap_use_ocr) if vizcap_use_ocr is None else bool(vizcap_use_ocr)
            )
            try:
                payload = vizcap.caption_frame(
                    frame_rgb=frame_rgb,
                    transcript_hint=hint,
                    use_yolo=use_yolo,
                    use_ocr=use_ocr,
                )
            except Exception:
                self._rebuild_vizcap()
                recovered = True
                payload = self._vizcap.caption_frame(
                    frame_rgb=frame_rgb,
                    transcript_hint=hint,
                    use_yolo=use_yolo,
                    use_ocr=use_ocr,
                )
            latency_ms = float(payload.get("latency_ms", (perf_counter() - t0) * 1000.0))
            caption_exact = str(payload.get("caption", "")).strip()
            answer = _normalize_text(caption_exact)
            answer_before_bypass = answer
            raw_caption_exact = str(payload.get("raw_caption", "")).strip()
            raw_caption = _normalize_text(raw_caption_exact)
            fallback_applied = bool(payload.get("fallback_applied", False))
            fallback_candidate = _clean_bypass_candidate(payload.get("fallback_candidate", ""))
            fallback_bypassed = False
            bypass_source = ""
            bypass_requested = bool(bypass_uncertain)
            bypass_triggered = fallback_applied or _is_uncertain_text(answer)
            yolo_labels = _normalize_text(payload.get("yolo_labels", ""))
            ocr_text = _normalize_text(payload.get("ocr_text", ""))
            if bypass_requested:
                # Strict raw mode: bypass all orchestration fallback logic.
                if raw_caption_exact:
                    answer = raw_caption_exact
                    bypass_source = "raw_caption"
                else:
                    answer = caption_exact
                    bypass_source = "caption"
            elif bypass_triggered:
                raw_bypass_candidate = _clean_bypass_candidate(raw_caption)
                candidate_order: list[tuple[str, str]] = [
                    ("fallback_candidate", fallback_candidate),
                    ("raw_caption", raw_bypass_candidate),
                ]
                if yolo_labels:
                    candidate_order.append(("yolo_labels", f"I can see: {yolo_labels}."))
                if ocr_text:
                    candidate_order.append(("ocr_text", f"Visible text: {ocr_text}."))
                candidate_order.append(
                    (
                        "generic",
                        "Unable to answer confidently from this view; try another angle or move closer.",
                    )
                )
                for source, candidate in candidate_order:
                    candidate_clean = _clean_bypass_candidate(candidate)
                    if not _is_usable_bypass_candidate(candidate_clean):
                        continue
                    answer = candidate_clean
                    fallback_bypassed = True
                    bypass_source = source
                    break

            backend = "vizcap_recovered" if recovered else "vizcap"
            if bypass_requested:
                backend = f"{backend}_raw"
            elif fallback_bypassed:
                backend = f"{backend}_fallback"
            final_answer = answer if bypass_requested else (answer or NO_CONFIDENT_ANSWER_SENTENCE)
            return _VLMAnswer(
                answer=final_answer,
                latency_ms=latency_ms,
                route="open",
                attempts=1,
                backend=backend,
                metadata={
                    "vizcap_fallback_applied": fallback_applied,
                    "vizcap_fallback_bypassed": fallback_bypassed,
                    "vizcap_bypass_requested": bypass_requested,
                    "vizcap_bypass_triggered": bool(bypass_triggered),
                    "vizcap_bypass_source": bypass_source,
                    "vizcap_bypass_mode": "raw" if bypass_requested else "off",
                    "vizcap_answer_before_bypass": answer_before_bypass,
                    "vizcap_answer_after_bypass": answer,
                    "vizcap_uncertain_raw_caption": bool(_is_uncertain_text(raw_caption)),
                    "vizcap_uncertain_caption": bool(_is_uncertain_text(answer_before_bypass)),
                    "vizcap_fallback_candidate": fallback_candidate,
                    "vizcap_raw_caption": raw_caption,
                    "vizcap_use_yolo": use_yolo,
                    "vizcap_use_ocr": use_ocr,
                },
            )

        if getattr(self._smart_path.config, "simulate", True):
            qa = self._smart_path.answer_visual_question(prompt, frame_rgb=frame_rgb)
            latency_ms = (perf_counter() - t0) * 1000.0
            answer = " ".join(str(getattr(qa, "answer", "")).strip().split())
            route = str(getattr(qa, "route", "open"))
            attempts = int(getattr(qa, "attempts", 1))
            return _VLMAnswer(
                answer=answer or "I could not generate an answer.",
                latency_ms=latency_ms,
                route=route,
                attempts=attempts,
                backend="smart_path_simulate",
            )

        answer = ""
        try:
            ensure_models = getattr(self._smart_path, "_ensure_hardware_models", None)
            if callable(ensure_models):
                ensure_models()
            vlm_model = getattr(self._smart_path, "_vlm_model", None)
            if vlm_model is not None:
                answer = " ".join(str(vlm_model.ask(frame_rgb, prompt)).strip().split())
                clear_context = getattr(getattr(vlm_model, "_vlm", None), "clear_context", None)
                if callable(clear_context):
                    clear_context()
        except Exception:
            answer = ""

        if answer:
            latency_ms = (perf_counter() - t0) * 1000.0
            return _VLMAnswer(
                answer=answer,
                latency_ms=latency_ms,
                route="open",
                attempts=1,
                backend="vlm_direct",
            )

        qa = self._smart_path.answer_visual_question(prompt, frame_rgb=frame_rgb)
        latency_ms = (perf_counter() - t0) * 1000.0
        fallback_answer = " ".join(str(getattr(qa, "answer", "")).strip().split())
        return _VLMAnswer(
            answer=fallback_answer or "I could not generate an answer.",
            latency_ms=latency_ms,
            route=str(getattr(qa, "route", "open")),
            attempts=int(getattr(qa, "attempts", 1)),
            backend="smart_path_fallback",
        )
