"""
Smart path command handlers.

Smart-path execution is command-triggered and optimized for media-first testing:
  - image/video file inputs today
  - camera-fed frames later (via ingest_frame)
"""

from __future__ import annotations

import itertools
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from pipeline.face_db import FaceDB
from pipeline.yolo_postprocess import COCO_80_LABELS

log = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
VISION_ROOT = PROJECT_ROOT / "vision"

SMART_PATH_REQUIRED_HEFS = ("yolov11n.hef",)
VLM_HEF_CANDIDATES = ("qwen2_vl_2b_instruct.hef", "Qwen2-VL-2B-Instruct.hef")
OCR_DET_HEF_CANDIDATES = ("ocr_det.hef",)
OCR_REC_HEF_CANDIDATES = ("ocr.hef",)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".webm"}

_TARGET_SYNONYMS = {
    "person": {"person", "people", "human", "man", "woman", "boy", "girl", "pedestrian"},
    "couch": {"couch", "sofa"},
    "tv": {"tv", "television"},
    "cell phone": {"cell phone", "phone", "mobile", "mobile phone", "smartphone"},
    "dining table": {"dining table", "table"},
}

_QA_COLOR_WORDS = (
    "white",
    "black",
    "blue",
    "red",
    "green",
    "yellow",
    "brown",
    "gray",
    "grey",
    "orange",
    "pink",
    "purple",
    "gold",
    "silver",
    "tan",
    "beige",
    "maroon",
    "teal",
    "cream",
    "navy",
)

DeviceFactory = Callable[[], Any]
YoloFactory = Callable[[Any, Path], Any]
VLMFactory = Callable[[Any, Path], Any]
OCRFactory = Callable[[Any, Path, Path], Any]


@dataclass
class SmartPathConfig:
    simulate: bool = True
    hef_dir: Path | None = None
    vlm_hef_path: Path | None = None
    qa_profile: str = "latency"
    faces_dir: Path | None = None
    media_path: Path | None = None
    media_frame_step: int = 10
    loop_video: bool = True
    min_detection_score: float = 0.35
    face_match_threshold: float = 0.78
    prompt_version: int = 1
    # Image preprocessing (CLAHE + sharpen)
    enable_preprocessing: bool = False
    clahe_clip_limit: float = 2.0
    sharpen_strength: float = 0.3
    # Unanswerable detection mode: "prompt" | "heuristic" | "image_quality" | "none"
    unanswerable_mode: str = "heuristic"
    blur_threshold: float = 100.0
    # Fuzzy answer matching against train vocabulary
    answer_fuzzy_match: bool = False
    answer_vocabulary: dict | None = None  # route -> list of common answers
    # OCR-first for text routes
    use_ocr_first_text: bool = False
    # Optional route override to disable dynamic routing (e.g., "open")
    force_route: str | None = None
    # Context enrichment: "none" | "yolo" | "ocr" | "yolo_ocr"
    context_enrichment: str = "none"


@dataclass
class SmartPathQAResult:
    answer: str
    route: str
    attempts: int
    latency_ms: float
    context_block: str = ""


class SmartPath:
    def __init__(
        self,
        config: SmartPathConfig | None = None,
        labels: Sequence[str] | None = None,
        device_factory: DeviceFactory | None = None,
        yolo_factory: YoloFactory | None = None,
        vlm_factory: VLMFactory | None = None,
        ocr_factory: OCRFactory | None = None,
    ) -> None:
        self.config = config or SmartPathConfig()
        self._labels = list(labels) if labels is not None else COCO_80_LABELS
        self._labels_lower = {label.lower() for label in self._labels}

        default_faces_dir = VISION_ROOT / "models" / "faces"
        self._face_db = FaceDB(self.config.faces_dir or default_faces_dir)

        self._scene_cycle = itertools.cycle(
            [
                "Hallway ahead is mostly clear. Chair on your left at about one meter.",
                "Door straight ahead around three meters. Person moving on your right.",
                "Table edge ahead at one and a half meters. Floor looks clear.",
            ]
        )
        self._read_cycle = itertools.cycle(
            [
                "I can read: Exit, stairs down.",
                "I can read: Cafe menu and prices.",
                "I can read: Room 214, engineering lab.",
            ]
        )

        self._device_factory = device_factory
        self._yolo_factory = yolo_factory
        self._vlm_factory = vlm_factory
        self._ocr_factory = ocr_factory

        self._device: Any | None = None
        self._yolo_model: Any | None = None
        self._vlm_model: Any | None = None
        self._ocr_pipeline: Any | None = None

        self._media_path: Path | None = None
        self._media_kind: str = "none"
        self._image_frame_rgb: np.ndarray | None = None
        self._video_cap: cv2.VideoCapture | None = None
        self._last_frame_rgb: np.ndarray | None = None

        if self.config.media_path is not None:
            self.set_media_source(self.config.media_path)

    def validate_assets(self) -> list[Path]:
        if self.config.simulate:
            return []
        if self.config.hef_dir is None:
            return [Path("<missing-hef-dir>")]
        missing: list[Path] = []
        for hef_name in SMART_PATH_REQUIRED_HEFS:
            hef_path = self.config.hef_dir / hef_name
            if not hef_path.exists():
                missing.append(hef_path)
        return missing

    def feature_status(self) -> dict[str, Any]:
        status: dict[str, Any] = {
            "simulate": self.config.simulate,
            "qa_profile": self.config.qa_profile,
            "media_kind": self._media_kind,
            "media_path": str(self._media_path) if self._media_path is not None else None,
            "yolo_loaded": self._yolo_model is not None,
            "vlm_loaded": self._vlm_model is not None,
            "ocr_loaded": self._ocr_pipeline is not None,
            "face_records": len(self._face_db.list_records()),
        }
        if not self.config.simulate and self._yolo_model is None:
            try:
                self._ensure_hardware_models()
            except Exception as exc:
                status["hardware_error"] = str(exc)
            status["yolo_loaded"] = self._yolo_model is not None
            status["vlm_loaded"] = self._vlm_model is not None
            status["ocr_loaded"] = self._ocr_pipeline is not None
        return status

    def set_media_source(self, media_path: str | Path | None) -> None:
        self._close_video_capture()
        self._media_path = None
        self._media_kind = "none"
        self._image_frame_rgb = None

        if media_path is None:
            return

        path = Path(media_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Media source not found: {path}")

        suffix = path.suffix.lower()
        if suffix in _IMAGE_EXTS:
            frame_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame_bgr is None:
                raise RuntimeError(f"Failed to read image: {path}")
            self._image_frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            self._media_kind = "image"
        elif suffix in _VIDEO_EXTS:
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {path}")
            self._video_cap = cap
            self._media_kind = "video"
        else:
            raise ValueError(f"Unsupported media format: {path.suffix}")

        self._media_path = path

    def ingest_frame(self, frame_rgb: np.ndarray) -> None:
        """Inject a current RGB frame (for future camera integration)."""
        self._last_frame_rgb = np.asarray(frame_rgb, dtype=np.uint8).copy()

    def describe_scene(self, frame_rgb: np.ndarray | None = None) -> str:
        frame = self._resolve_frame(frame_rgb)
        if frame is None:
            if self.config.simulate:
                return next(self._scene_cycle)
            return "No frame available. Set --smart-media to an image or video path."

        if self.config.simulate:
            return self._simulate_scene_description(frame)

        try:
            self._ensure_hardware_models()
        except Exception as exc:
            return f"Smart-path hardware initialization failed: {exc}"

        if self._vlm_model is not None:
            try:
                text = str(self._vlm_model.describe(frame)).strip()
                if text and not self._looks_like_meta_response(text):
                    return text
                if text:
                    log.warning(
                        "VLM returned non-visual/meta response; falling back to detection summary: %s",
                        text,
                    )
            except Exception as exc:
                log.warning("VLM describe failed; falling back to detection summary: %s", exc)

        detections = self._collect_detections(frame)
        summary = self._summarize_detections(detections)
        if summary:
            return summary

        return self._simulate_scene_description(frame)

    def answer_visual_question(
        self,
        question: str,
        frame_rgb: np.ndarray | None = None,
    ) -> SmartPathQAResult:
        question_clean = self._qa_sanitize_question(question)
        if not question_clean:
            return SmartPathQAResult(answer="", route="open", attempts=0, latency_ms=0.0)

        frame = self._resolve_frame(frame_rgb)
        if frame is None:
            return SmartPathQAResult(
                answer="No frame available. Set --smart-media to an image or video path.",
                route="open",
                attempts=0,
                latency_ms=0.0,
            )

        forced_route = str(self.config.force_route or "").strip().lower()
        if forced_route in {"yes_no", "choice", "left_right", "color", "text_name", "text", "open"}:
            route = forced_route
        else:
            route = self._qa_classify_question(question_clean)
        pv = getattr(self.config, "prompt_version", 1) or 1

        context_block = ""
        if pv >= 5:
            ce = str(self.config.context_enrichment or "none").strip().lower()
            include_yolo = ce in {"yolo", "yolo_ocr"}
            include_ocr = ce in {"ocr", "yolo_ocr"}
            if include_yolo or include_ocr:
                context_block = self._build_context_block(frame, include_yolo, include_ocr)

        prompts = self._qa_build_prompts_versioned(
            question_clean, route, pv, context_block=context_block
        )
        profile = str(self.config.qa_profile or "balanced").strip().lower()

        if self.config.simulate:
            t0 = time.perf_counter()
            simulated = self._qa_simulate_answer(route, question_clean, frame)
            return SmartPathQAResult(
                answer=simulated,
                route=route,
                attempts=1,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            self._ensure_hardware_models()
        except Exception as exc:
            return SmartPathQAResult(
                answer=f"Smart-path hardware initialization failed: {exc}",
                route=route,
                attempts=0,
                latency_ms=0.0,
            )

        if profile == "latency":
            max_attempts_by_route = {
                "yes_no": 1,
                "left_right": 1,
                "choice": 1,
                "color": 1,
                "text_name": 1,
                "text": 1,
                "open": 1,
            }
            retry_budget_ms_by_route = {
                "yes_no": 1500.0,
                "left_right": 1500.0,
                "choice": 1500.0,
                "color": 1300.0,
                "text_name": 1500.0,
                "text": 1500.0,
                "open": 1400.0,
            }
        elif profile == "accuracy":
            max_attempts_by_route = {
                "yes_no": 2,
                "left_right": 2,
                "choice": 2,
                "color": 1,
                "text_name": 2,
                "text": 2,
                "open": 1,
            }
            retry_budget_ms_by_route = {
                "yes_no": 3200.0,
                "left_right": 3000.0,
                "choice": 3000.0,
                "color": 2000.0,
                "text_name": 3200.0,
                "text": 3600.0,
                "open": 2200.0,
            }
        elif profile == "adaptive":
            # Selective extra thinking: retry only on hard routes or weak first outputs.
            max_attempts_by_route = {
                "yes_no": 2,
                "left_right": 1,
                "choice": 2,
                "color": 1,
                "text_name": 2,
                "text": 2,
                "open": 1,
            }
            retry_budget_ms_by_route = {
                "yes_no": 2500.0,
                "left_right": 1600.0,
                "choice": 2500.0,
                "color": 1500.0,
                "text_name": 3000.0,
                "text": 3400.0,
                "open": 1800.0,
            }
        else:
            max_attempts_by_route = {
                "yes_no": 2,
                "left_right": 2,
                "choice": 1,
                "color": 1,
                "text_name": 1,
                "text": 1,
                "open": 1,
            }
            retry_budget_ms_by_route = {
                "yes_no": 2200.0,
                "left_right": 2200.0,
                "choice": 2200.0,
                "color": 1600.0,
                "text_name": 2200.0,
                "text": 2200.0,
                "open": 1800.0,
            }

        if profile in {"accuracy", "ocr_first"} and route == "text":
            prompts = [*prompts, question_clean]
        if profile == "accuracy" and route == "text_name":
            prompts = [*prompts, f"Return only key name words. Question: {question_clean}"]
        if profile == "adaptive":
            if route in {"yes_no", "choice", "text"}:
                prompts = [*prompts, question_clean]
            if route == "text_name":
                prompts = [
                    *prompts,
                    f"Return only key name words. Question: {question_clean}",
                    question_clean,
                ]

        if profile == "ocr_first" and route in {"text", "text_name"} and self._ocr_pipeline is not None:
            t_ocr = time.perf_counter()
            ocr_text = self.read_text(frame_rgb=frame).strip()
            ocr_latency_ms = (time.perf_counter() - t_ocr) * 1000.0
            if ocr_text and "cannot read" not in ocr_text.lower() and "no frame" not in ocr_text.lower():
                return SmartPathQAResult(
                    answer=ocr_text, route=route, attempts=1, latency_ms=ocr_latency_ms
                )

        t0 = time.perf_counter()
        best_text = ""
        best_score = -1e9
        attempts = 0

        max_attempts = max(1, max_attempts_by_route.get(route, 1))
        for attempts, prompt in enumerate(prompts[:max_attempts], start=1):
            if attempts > 1:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if elapsed_ms > retry_budget_ms_by_route.get(route, 2200.0):
                    break

            self._qa_reset_vlm_context()
            raw = self._qa_ask_vlm(frame, prompt).strip()
            canon = self._qa_canonicalize_response(raw, route, question_clean)
            candidate = canon if canon else raw
            score = self._qa_response_score(candidate, route, question_clean)
            if score > best_score:
                best_score = score
                best_text = candidate

            if profile == "adaptive":
                norm_cand = self._qa_normalize_text(candidate)
                weak_tokens = {
                    "",
                    "unanswerable",
                    "unknown",
                    "not sure",
                    "cannot read",
                    "can not read",
                    "cannot see",
                    "can not see",
                }
                weak = norm_cand in weak_tokens or score < 0.0
                if route == "yes_no":
                    weak = weak or canon not in {"yes", "no"}
                elif route == "choice":
                    weak = weak or not bool(canon)
                elif route in {"text", "text_name"}:
                    weak = (
                        weak or not bool(canon) or self._qa_is_bad_response(canon, question_clean, route)
                    )

                if weak and attempts < max_attempts:
                    continue
                break

            if route == "yes_no" and canon in {"yes", "no"}:
                best_text = canon
                break
            if route == "left_right" and canon in {"left", "right"}:
                best_text = canon
                break
            if route == "choice" and bool(canon):
                best_text = canon
                break
            if route == "color" and bool(canon):
                best_text = canon
                break
            if (
                route in {"text", "text_name"}
                and bool(canon)
                and not self._qa_is_bad_response(canon, question_clean, route)
            ):
                best_text = canon
                break
            if route == "open" and not self._qa_is_bad_response(candidate, question_clean, route):
                best_text = candidate
                break

        if best_score < -50.0 and route in {"text", "text_name", "open"}:
            best_text = ""

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if not best_text and route in {"text", "text_name"} and self._ocr_pipeline is not None:
            ocr_text = self.read_text(frame_rgb=frame)
            if ocr_text and "cannot read" not in ocr_text.lower():
                best_text = ocr_text

        return SmartPathQAResult(
            answer=best_text.strip(),
            route=route,
            attempts=attempts,
            latency_ms=latency_ms,
            context_block=context_block,
        )

    def find_object(self, target: str | None, frame_rgb: np.ndarray | None = None) -> str:
        if not target:
            return "Tell me what object to find."
        target_norm = target.strip().lower()
        if not target_norm:
            return "Tell me what object to find."

        frame = self._resolve_frame(frame_rgb)
        if frame is None:
            return "No frame available. Set --smart-media to an image or video path."

        if self.config.simulate:
            stem = self._media_path.stem.lower() if self._media_path is not None else ""
            if target_norm.replace(" ", "_") in stem or target_norm in stem:
                return f"{target_norm} likely appears in this media."
            return f"Simulation mode cannot reliably confirm {target_norm}. Use hardware mode for real detection."

        try:
            self._ensure_hardware_models()
        except Exception as exc:
            return f"Smart-path hardware initialization failed: {exc}"

        detections = self._collect_detections(frame)
        if not detections:
            return "I cannot detect objects in the current frame."

        aliases = self._target_aliases(target_norm)
        matches = [d for d in detections if self._label_matches_target(d["label"], target_norm, aliases)]
        if matches:
            best = sorted(matches, key=lambda d: (d["distance_m"], -d["score"]))[0]
            return (
                f"{best['label']} is {best['direction']} at about {best['distance_m']:.1f} meters "
                f"(score {best['score']:.2f})."
            )

        if target_norm not in self._labels_lower:
            return (
                f"I could not find {target_norm}. Current detector is COCO-class based; "
                "open-vocabulary YOLO-World wiring is a follow-up."
            )
        return f"{target_norm} is not visible in this frame."

    def read_text(self, frame_rgb: np.ndarray | None = None) -> str:
        frame = self._resolve_frame(frame_rgb)
        if frame is None:
            if self.config.simulate:
                return next(self._read_cycle)
            return "No frame available. Set --smart-media to an image or video path."

        if self.config.simulate:
            stem = self._media_path.stem.lower() if self._media_path is not None else ""
            if any(token in stem for token in ("ocr", "text", "sign", "barcode")):
                return "Simulation hint: this frame likely contains readable text."
            return next(self._read_cycle)

        try:
            self._ensure_hardware_models()
        except Exception as exc:
            return f"Smart-path hardware initialization failed: {exc}"

        if self._ocr_pipeline is None:
            return "OCR models are not available. Add ocr_det.hef and ocr.hef to models/hef."

        try:
            text = str(self._ocr_pipeline.read(frame)).strip()
            if text:
                return text
        except Exception as exc:
            log.warning("OCR read failed: %s", exc)
            return "I detected text regions but could not read them clearly."

        return "I cannot read any text in the current view."

    def identify_person(self, frame_rgb: np.ndarray | None = None) -> str:
        frame = self._resolve_frame(frame_rgb)
        if frame is None:
            if self.config.simulate:
                return "I do not see a known person in the current frame."
            return "No frame available. Set --smart-media to an image or video path."

        if self.config.simulate:
            stem = self._media_path.stem.lower() if self._media_path is not None else ""
            if "face" in stem or "person" in stem or "zidane" in stem:
                return "Simulation mode: person likely present, but identity matching is disabled."
            return "I do not see a known person in the current frame."

        try:
            self._ensure_hardware_models()
        except Exception as exc:
            return f"Smart-path hardware initialization failed: {exc}"

        detections = self._collect_detections(frame)
        people = [d for d in detections if d["label"] == "person"]
        if not people:
            return "I do not see a person in the current frame."

        nearest = sorted(people, key=lambda d: d["distance_m"])[0]
        records = self._face_db.list_records()

        if records:
            embedding = self._person_embedding_from_bbox(frame, nearest["bbox"])
            if embedding is not None:
                name, score = self._face_db.match(embedding, threshold=self.config.face_match_threshold)
                if name is not None:
                    return f"{name} is {nearest['direction']} (match {score:.2f})."

        plural = "people" if len(people) != 1 else "person"
        if not records:
            return (
                f"I see {len(people)} {plural}; closest is {nearest['direction']} at about "
                f"{nearest['distance_m']:.1f} meters. No enrolled identities yet."
            )
        return (
            f"I see {len(people)} {plural}; closest is {nearest['direction']} at about "
            f"{nearest['distance_m']:.1f} meters, but no face match was found."
        )

    def count_people(self, frame_rgb: np.ndarray | None = None) -> str:
        frame = self._resolve_frame(frame_rgb)
        if frame is None:
            if self.config.simulate:
                return "Simulation mode cannot reliably count people."
            return "No frame available. Set --smart-media to an image or video path."

        if self.config.simulate:
            return "Simulation mode cannot reliably count people. Use hardware mode for real detection."

        try:
            self._ensure_hardware_models()
        except Exception as exc:
            return f"Smart-path hardware initialization failed: {exc}"

        detections = self._collect_detections(frame)
        people = [d for d in detections if d["label"] == "person"]
        if not people:
            return "I do not see any people right now."

        nearest = sorted(people, key=lambda d: d["distance_m"])[0]
        return (
            f"I see {len(people)} people right now. Closest person is {nearest['direction']} "
            f"at about {nearest['distance_m']:.1f} meters."
        )

    def is_path_clear(self, frame_rgb: np.ndarray | None = None) -> str:
        frame = self._resolve_frame(frame_rgb)
        if frame is None:
            if self.config.simulate:
                return "Simulation mode cannot reliably verify path clearance."
            return "No frame available. Set --smart-media to an image or video path."

        if self.config.simulate:
            return "Simulation mode cannot reliably verify if the path ahead is clear."

        try:
            self._ensure_hardware_models()
        except Exception as exc:
            return f"Smart-path hardware initialization failed: {exc}"

        detections = self._collect_detections(frame)
        if not detections:
            return "In front of you looks clear to walk."

        ahead_near = [d for d in detections if d["direction"] == "ahead" and d["distance_m"] <= 2.0]
        if ahead_near:
            nearest = sorted(ahead_near, key=lambda d: d["distance_m"])[0]
            return (
                f"In front of you is not empty to walk. {nearest['label']} is ahead "
                f"at about {nearest['distance_m']:.1f} meters."
            )

        return "In front of you looks mostly clear for the next two meters."

    def enroll_person(self, name: str, frame_rgb: np.ndarray | None = None) -> str:
        name = name.strip()
        if not name:
            return "Provide a person name to enroll."

        frame = self._resolve_frame(frame_rgb)
        if frame is None:
            return "No frame available. Set --smart-media to an image or video path."

        bbox = (0.0, 0.0, 1.0, 1.0)
        if not self.config.simulate:
            try:
                self._ensure_hardware_models()
                detections = self._collect_detections(frame)
                people = [d for d in detections if d["label"] == "person"]
                if people:
                    bbox = sorted(people, key=lambda d: d["distance_m"])[0]["bbox"]
            except Exception:
                # If detection fails we still allow whole-frame enrollment.
                pass

        embedding = self._person_embedding_from_bbox(frame, bbox)
        if embedding is None:
            return "Could not extract a usable embedding from the current frame."

        path = self._face_db.enroll(name, embedding)
        return f"Enrolled {name} at {path}."

    def close(self) -> None:
        self._close_video_capture()
        self._close_resource(self._ocr_pipeline)
        self._close_resource(self._vlm_model)
        self._close_resource(self._yolo_model)
        self._ocr_pipeline = None
        self._vlm_model = None
        self._yolo_model = None
        self._device = None

    def _ensure_hardware_factories(self) -> None:
        if (
            self._device_factory is not None
            and self._yolo_factory is not None
            and self._vlm_factory is not None
            and self._ocr_factory is not None
        ):
            return

        try:
            from pipeline.hailo_models import OCRPipeline, Qwen2VLModel, SharedHailoDevice, YoloV11nModel
        except ImportError as exc:
            raise RuntimeError(
                "Hardware mode requires Hailo runtime wrappers. Run with --mode simulate if unavailable."
            ) from exc

        self._device_factory = self._device_factory or SharedHailoDevice
        self._yolo_factory = self._yolo_factory or YoloV11nModel
        self._vlm_factory = self._vlm_factory or Qwen2VLModel
        self._ocr_factory = self._ocr_factory or OCRPipeline

    def _ensure_hardware_models(self) -> None:
        if self.config.simulate:
            return
        if self.config.hef_dir is None:
            raise RuntimeError("SmartPathConfig.hef_dir is required in hardware mode.")

        self._ensure_hardware_factories()
        assert self._device_factory is not None
        assert self._yolo_factory is not None
        assert self._vlm_factory is not None
        assert self._ocr_factory is not None

        if self._device is None:
            self._device = self._device_factory()

        if self._yolo_model is None:
            yolo_hef = self.config.hef_dir / SMART_PATH_REQUIRED_HEFS[0]
            self._yolo_model = self._yolo_factory(self._device, yolo_hef)

        if self._vlm_model is None:
            qwen_hef: Path | None = None
            if self.config.vlm_hef_path is not None:
                candidate = self.config.vlm_hef_path.expanduser().resolve()
                if candidate.exists():
                    qwen_hef = candidate
                else:
                    log.warning("Configured VLM HEF does not exist: %s", candidate)
            if qwen_hef is None:
                qwen_hef = self._pick_existing_hef(VLM_HEF_CANDIDATES)
            if qwen_hef is not None:
                try:
                    self._vlm_model = self._vlm_factory(self._device, qwen_hef)
                except Exception as exc:
                    log.warning(
                        "Qwen2-VL load failed (%s); detection summary fallback will be used.", exc
                    )

        if self._ocr_pipeline is None:
            ocr_det_hef = self._pick_existing_hef(OCR_DET_HEF_CANDIDATES)
            ocr_rec_hef = self._pick_existing_hef(OCR_REC_HEF_CANDIDATES)
            if ocr_det_hef is not None and ocr_rec_hef is not None:
                try:
                    self._ocr_pipeline = self._ocr_factory(self._device, ocr_det_hef, ocr_rec_hef)
                except Exception as exc:
                    log.warning("OCR pipeline load failed (%s).", exc)

    def _pick_existing_hef(self, names: Sequence[str]) -> Path | None:
        if self.config.hef_dir is None:
            return None
        for name in names:
            path = self.config.hef_dir / name
            if path.exists():
                return path
        return None

    def _resolve_frame(self, frame_rgb: np.ndarray | None) -> np.ndarray | None:
        if frame_rgb is not None:
            frame = np.asarray(frame_rgb, dtype=np.uint8)
            if frame.ndim != 3 or frame.shape[2] != 3:
                return None
            self._last_frame_rgb = frame.copy()
            return frame

        media_frame = self._read_media_frame()
        if media_frame is not None:
            return media_frame

        if self._last_frame_rgb is not None:
            return self._last_frame_rgb.copy()
        return None

    def _read_media_frame(self) -> np.ndarray | None:
        if self._media_kind == "image" and self._image_frame_rgb is not None:
            frame = self._image_frame_rgb.copy()
            self._last_frame_rgb = frame
            return frame

        if self._media_kind != "video" or self._video_cap is None:
            return None

        frame_bgr: np.ndarray | None = None
        step = max(1, int(self.config.media_frame_step))
        for _ in range(step):
            ok, candidate = self._video_cap.read()
            if not ok or candidate is None:
                if not self.config.loop_video:
                    return None
                self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, candidate = self._video_cap.read()
                if not ok or candidate is None:
                    return None
            frame_bgr = candidate

        if frame_bgr is None:
            return None

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._last_frame_rgb = frame_rgb
        return frame_rgb

    def _close_video_capture(self) -> None:
        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None

    @staticmethod
    def _close_resource(obj: Any | None) -> None:
        if obj is None:
            return
        close = getattr(obj, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                log.warning("Resource close failed: %s", exc)

    @staticmethod
    def _normalize_bbox_yxyx(
        box_yxyx: Sequence[float],
        frame_shape: tuple[int, int],
    ) -> tuple[float, float, float, float]:
        frame_h, frame_w = frame_shape
        y1, x1, y2, x2 = [float(v) for v in box_yxyx[:4]]

        normalized = max(abs(y1), abs(x1), abs(y2), abs(x2)) <= 1.5
        if not normalized:
            y1 /= max(frame_h, 1)
            y2 /= max(frame_h, 1)
            x1 /= max(frame_w, 1)
            x2 /= max(frame_w, 1)

        nx1 = float(np.clip(min(x1, x2), 0.0, 1.0))
        ny1 = float(np.clip(min(y1, y2), 0.0, 1.0))
        nx2 = float(np.clip(max(x1, x2), 0.0, 1.0))
        ny2 = float(np.clip(max(y1, y2), 0.0, 1.0))
        return (nx1, ny1, nx2, ny2)

    @staticmethod
    def _direction_from_bbox(bbox_xyxy_norm: tuple[float, float, float, float]) -> str:
        x1, _y1, x2, _y2 = bbox_xyxy_norm
        center = (x1 + x2) * 0.5
        if center < 0.33:
            return "left"
        if center > 0.66:
            return "right"
        return "ahead"

    @staticmethod
    def _distance_from_bbox(bbox_xyxy_norm: tuple[float, float, float, float]) -> float:
        x1, y1, x2, y2 = bbox_xyxy_norm
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area >= 0.30:
            return 0.5
        if area >= 0.18:
            return 0.8
        if area >= 0.10:
            return 1.2
        if area >= 0.05:
            return 1.8
        if area >= 0.02:
            return 2.8
        return 4.0

    def _collect_detections(self, frame_rgb: np.ndarray) -> list[dict[str, Any]]:
        if self._yolo_model is None:
            return []

        raw = self._yolo_model.infer(frame_rgb)
        boxes = raw.get("detection_boxes", []) or []
        class_ids = raw.get("detection_classes", []) or []
        scores = raw.get("detection_scores", []) or []
        n = min(int(raw.get("num_detections", 0)), len(boxes), len(class_ids), len(scores))
        if n <= 0:
            return []

        detections: list[dict[str, Any]] = []
        for i in range(n):
            score = float(scores[i])
            if score < self.config.min_detection_score:
                continue
            class_id = int(class_ids[i])
            label = self._labels[class_id] if 0 <= class_id < len(self._labels) else f"class_{class_id}"
            bbox = self._normalize_bbox_yxyx(boxes[i], frame_rgb.shape[:2])
            detections.append(
                {
                    "label": label,
                    "score": score,
                    "bbox": bbox,
                    "direction": self._direction_from_bbox(bbox),
                    "distance_m": self._distance_from_bbox(bbox),
                }
            )

        detections.sort(key=lambda d: d["distance_m"])
        return detections

    def _summarize_detections(self, detections: list[dict[str, Any]]) -> str | None:
        if not detections:
            return None
        counts = Counter(d["label"] for d in detections)
        top_labels = ", ".join(
            [f"{label} x{count}" if count > 1 else label for label, count in counts.most_common(3)]
        )
        nearest = detections[0]
        return (
            f"I can see {top_labels}. Closest is {nearest['label']} {nearest['direction']} "
            f"at about {nearest['distance_m']:.1f} meters."
        )

    @staticmethod
    def _format_yolo_context(detections: list[dict[str, Any]], max_objects: int = 5) -> str:
        """Format YOLO detections as a concise context string for VLM prompts."""
        if not detections:
            return ""
        # Deduplicate by label — keep highest confidence per label
        best_by_label: dict[str, dict[str, Any]] = {}
        for det in detections:
            label = det["label"]
            if label not in best_by_label or det["score"] > best_by_label[label]["score"]:
                best_by_label[label] = det
        # Sort by confidence descending, take top-N
        top = sorted(best_by_label.values(), key=lambda d: d["score"], reverse=True)[:max_objects]
        # Map "ahead" → "center" for VQA context
        dir_map = {"ahead": "center", "left": "left", "right": "right"}
        parts = [f"{d['label']} ({dir_map.get(d['direction'], d['direction'])})" for d in top]
        return ", ".join(parts)

    def _extract_ocr_context(self, frame_rgb: np.ndarray, max_chars: int = 80) -> str:
        """Extract visible text from frame using the OCR pipeline."""
        if self._ocr_pipeline is None:
            return ""
        try:
            raw = str(self._ocr_pipeline.read(frame_rgb)).strip()
        except Exception as exc:
            log.warning("OCR context extraction failed: %s", exc)
            return ""
        if not raw:
            return ""
        # Strip the "I can read: " prefix OCRPipeline adds
        prefix = "I can read: "
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
        # Filter sentinel messages
        lowered = raw.lower()
        sentinels = (
            "cannot read",
            "could not read",
            "couldn't read",
            "no text",
            "not readable",
            "unable to read",
            "detected text regions",
        )
        if any(s in lowered for s in sentinels):
            return ""
        compact = raw[:max_chars].strip()
        # Ignore very short/noisy OCR snippets (single character or punctuation).
        tokens = [t for t in re.findall(r"[a-z0-9]+", compact.lower()) if len(t) > 1]
        if not tokens:
            return ""
        return compact

    def _build_context_block(
        self,
        frame_rgb: np.ndarray,
        include_yolo: bool = False,
        include_ocr: bool = False,
    ) -> str:
        """Build a context hint block from YOLO detections and/or OCR text."""
        lines: list[str] = []
        if include_yolo:
            detections = self._collect_detections(frame_rgb)
            yolo_text = self._format_yolo_context(detections)
            if yolo_text:
                lines.append(f"Objects detected: {yolo_text}")
        if include_ocr:
            ocr_text = self._extract_ocr_context(frame_rgb)
            if ocr_text:
                lines.append(f'Text visible: "{ocr_text}"')
        if not lines:
            return ""
        return "[Context hints - not guaranteed accurate]\n" + "\n".join(lines)

    @staticmethod
    def _simulate_scene_description(frame_rgb: np.ndarray) -> str:
        h, w = frame_rgb.shape[:2]
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        brightness = float(np.mean(gray))
        if brightness < 65:
            lighting = "dim"
        elif brightness > 170:
            lighting = "bright"
        else:
            lighting = "moderately lit"

        edges = cv2.Canny(gray, 80, 160)
        edge_ratio = float(np.count_nonzero(edges)) / max(edges.size, 1)
        if edge_ratio > 0.10:
            complexity = "busy visual detail"
        elif edge_ratio > 0.04:
            complexity = "moderate visual detail"
        else:
            complexity = "simple visual structure"

        return f"Simulation scene summary: {lighting}, {complexity}, frame size {w}x{h}."

    @staticmethod
    def _looks_like_meta_response(text: str) -> bool:
        lowered = text.lower()
        bad_markers = (
            "i am a large language model",
            "i am an ai language model",
            "as a language model",
            "i cannot see",
            "i can't see",
            "cannot view images",
            "can't view images",
        )
        return any(marker in lowered for marker in bad_markers)

    @staticmethod
    def _target_aliases(target_norm: str) -> set[str]:
        aliases = {target_norm}
        singular = target_norm[:-1] if target_norm.endswith("s") else target_norm
        aliases.add(singular)
        for canonical, values in _TARGET_SYNONYMS.items():
            if target_norm in values or singular in values or target_norm == canonical:
                aliases.update(values)
                aliases.add(canonical)
        return aliases

    @staticmethod
    def _label_matches_target(label: str, target_norm: str, aliases: set[str]) -> bool:
        label_norm = label.lower()
        if label_norm in aliases:
            return True
        if target_norm in label_norm or label_norm in target_norm:
            return True
        return False

    @staticmethod
    def _bbox_to_pixel_crop(
        frame_rgb: np.ndarray,
        bbox_xyxy_norm: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        h, w = frame_rgb.shape[:2]
        x1 = int(np.clip(bbox_xyxy_norm[0] * w, 0, w - 1))
        y1 = int(np.clip(bbox_xyxy_norm[1] * h, 0, h - 1))
        x2 = int(np.clip(bbox_xyxy_norm[2] * w, x1 + 1, w))
        y2 = int(np.clip(bbox_xyxy_norm[3] * h, y1 + 1, h))
        crop = frame_rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return crop

    def _person_embedding_from_bbox(
        self,
        frame_rgb: np.ndarray,
        bbox_xyxy_norm: tuple[float, float, float, float],
    ) -> list[float] | None:
        crop = self._bbox_to_pixel_crop(frame_rgb, bbox_xyxy_norm)
        if crop is None:
            return None

        # Approximate face region as upper body crop.
        face_like = crop[: max(8, int(crop.shape[0] * 0.45)), :]
        if face_like.size == 0:
            return None

        gray = cv2.cvtColor(face_like, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (32, 32))
        vec = resized.astype(np.float32).reshape(-1)
        vec -= float(vec.mean())
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            return None
        vec /= norm
        return vec.tolist()

    @staticmethod
    def _qa_sanitize_question(question: str) -> str:
        cleaned = re.sub(r"[<>|]+", " ", str(question))
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def _qa_normalize_text(text: str) -> str:
        cleaned = text.lower().strip()
        cleaned = re.sub(r"<\|im_end\|>", "", cleaned)
        cleaned = re.sub(r"[^a-z0-9 ]+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def _qa_has_text_query_cues(q: str) -> bool:
        return any(
            token in q
            for token in (
                "what does",
                "what do",
                "says",
                "say",
                "error message",
                "written",
                "read",
                "text",
                "screen",
                "label",
                "letters",
                "number",
                "coupon",
                "price tag",
                "card",
                "pamphlet",
                "forecast",
                "code",
                "message",
                "what is on",
                "what's on",
            )
        )

    @classmethod
    def _qa_extract_choice_options(cls, question: str) -> tuple[str, str] | None:
        q = cls._qa_sanitize_question(question.lower())
        if " or " not in q:
            return None

        left, right = q.split(" or ", 1)

        def clean_side(text: str, take_last: bool) -> str:
            t = re.sub(r"[^a-z0-9 ]+", " ", text).strip()
            t = re.sub(
                r"^(is|are|was|were|do|does|did|can|could|would|should|will|it|this|that|there|to|the|a|an|of|still|say|have|has|had|be)\s+",
                "",
                t,
            )
            words = [w for w in t.split() if w]
            if not words:
                return ""
            chunk = words[-3:] if take_last else words[:3]
            candidate = " ".join(chunk).strip()
            candidate = re.sub(
                r"^(is|are|was|were|do|does|did|can|could|would|should|will|it|this|that|there|to|the|a|an|of|still|say|be)\s+",
                "",
                candidate,
            ).strip()
            return re.sub(r"\s+", " ", candidate)

        opt1 = clean_side(left, take_last=True)
        opt2 = clean_side(right, take_last=False)
        if not opt1 or not opt2:
            return None
        if opt1 == opt2:
            return None
        if len(opt1) > 24 or len(opt2) > 24:
            return None
        return opt1, opt2

    @classmethod
    def _qa_looks_like_object_question(cls, question: str) -> bool:
        qn = cls._qa_sanitize_question(question.lower())
        qn = re.sub(r"[?.!]+$", "", qn).strip()
        if qn in {"is this", "is this item", "is this picture"}:
            return True
        patterns = (
            "what is this",
            "what is in this picture",
            "what is this item",
            "what is in this image",
            "what is this picture of",
            "what is this a picture of",
            "what is in this photo",
            "can you tell what this is",
            "can you tell me what this is",
            "can you tell me what this is a picture of",
        )
        if not any(qn.startswith(p) for p in patterns):
            return False
        if any(
            token in qn
            for token in (
                "color",
                "colour",
                "pattern",
                "say",
                "says",
                "text",
                "screen",
                "doing",
                "look like",
                "forecast",
            )
        ):
            return False
        return True

    @classmethod
    def _qa_classify_question(cls, question: str) -> str:
        q = question.lower().strip()
        q_simple = re.sub(r"^(hi|hello|hey)[^a-z0-9]+", "", q).strip()

        if ("left" in q or "right" in q) and ("which" in q or "one" in q):
            return "left_right"
        if "which one" in q and any(c in q for c in _QA_COLOR_WORDS):
            return "left_right"

        if (
            " or " in q
            and "yes or no" not in q
            and not q_simple.startswith(("is there ", "are there "))
            and cls._qa_extract_choice_options(q) is not None
        ):
            return "choice"

        if cls._qa_looks_like_object_question(q):
            return "open"

        if ("color" in q or "colour" in q) and ("pattern" not in q and "describe" not in q):
            return "color"

        if any(token in q for token in ("title", "name", "store", "medicine", "drink", "theme", "them")):
            return "text_name"

        text_cues = cls._qa_has_text_query_cues(q)
        if text_cues and not q_simple.startswith(
            ("is there ", "are there ", "can you see ", "could you see ")
        ):
            return "text"

        if ("what " in q and q_simple.startswith(("is ", "are "))) and (" and " in q or "," in q):
            return "open"

        if (
            q_simple.startswith(
                (
                    "is ",
                    "are ",
                    "do ",
                    "does ",
                    "did ",
                    "was ",
                    "were ",
                    "has ",
                    "have ",
                    "had ",
                    "can you see ",
                    "could you see ",
                )
            )
            or "confirm" in q
            or "indeed" in q
            or "are you able" in q
            or "does it " in q
            or "is it " in q
        ):
            return "yes_no"

        if text_cues:
            return "text"

        return "open"

    @classmethod
    def _qa_build_prompts(cls, question: str, route: str) -> list[str]:
        q = cls._qa_sanitize_question(question)
        if route == "yes_no":
            return [q, f"Answer with one word only: yes or no. Question: {q}"]
        if route == "choice":
            options = cls._qa_extract_choice_options(q)
            if options is not None:
                opt1, opt2 = options
                return [f"Answer with only one option: {opt1} or {opt2}. Question: {q}"]
            return [q]
        if route == "left_right":
            return [q, f"Answer with one word only: left or right. Question: {q}"]
        if route == "color":
            return [f"Answer with color words only (1 to 3 words). Question: {q}"]
        if route == "text_name":
            return [
                f"Read visible name/title/brand text and answer with only that text (1 to 5 words). Question: {q}",
                q,
            ]
        if route == "text":
            return [f"Read visible text carefully and answer in at most 8 words. Question: {q}"]
        return [f"Answer briefly in 1 to 6 words only. Question: {q}", q]

    @classmethod
    def _qa_build_prompts_v2(cls, question: str, route: str) -> list[str]:
        """V2: Tighter prompts for brevity + unanswerable self-report."""
        q = cls._qa_sanitize_question(question)
        unanswerable_hint = " If the image is too blurry or unclear to answer, say 'unanswerable'."

        if route == "yes_no":
            return [
                f"Answer with one word only: yes or no.{unanswerable_hint} Question: {q}",
            ]
        if route == "choice":
            options = cls._qa_extract_choice_options(q)
            if options is not None:
                opt1, opt2 = options
                return [
                    f"Answer with only one option: {opt1} or {opt2}.{unanswerable_hint} Question: {q}"
                ]
            return [f"Choose one option.{unanswerable_hint} Question: {q}"]
        if route == "left_right":
            return [f"Answer with one word only: left or right.{unanswerable_hint} Question: {q}"]
        if route == "color":
            return [f"Answer with color words only (1 to 3 words).{unanswerable_hint} Question: {q}"]
        if route == "text_name":
            return [
                f"Read the exact visible text. Reply with only that text, at most 5 words.{unanswerable_hint} Question: {q}",
                q,
            ]
        if route == "text":
            return [
                f"Read the exact visible text. Reply with only that text, at most 5 words.{unanswerable_hint} Question: {q}",
            ]
        # open
        return [f"Answer in exactly 1 to 3 words.{unanswerable_hint} Question: {q}"]

    @classmethod
    def _qa_build_prompts_v3(cls, question: str, route: str) -> list[str]:
        """V3: Unanswerable hint only on text/text_name routes; removed from others."""
        q = cls._qa_sanitize_question(question)
        text_hint = " If the image is too blurry or unclear to read, say 'unanswerable'."

        if route == "yes_no":
            return [f"Answer with one word only: yes or no. Question: {q}"]
        if route == "choice":
            options = cls._qa_extract_choice_options(q)
            if options is not None:
                opt1, opt2 = options
                return [f"Answer with only one option: {opt1} or {opt2}. Question: {q}"]
            return [f"Choose one option. Question: {q}"]
        if route == "left_right":
            return [f"Answer with one word only: left or right. Question: {q}"]
        if route == "color":
            return [f"Answer with color words only (1 to 3 words). Question: {q}"]
        if route == "text_name":
            return [
                f"Read the exact visible text. Reply with only that text, at most 5 words.{text_hint} Question: {q}",
                q,
            ]
        if route == "text":
            return [
                f"Read the exact visible text. Reply with only that text, at most 5 words.{text_hint} Question: {q}",
            ]
        # open
        return [f"Answer in exactly 1 to 3 words. Question: {q}"]

    @classmethod
    def _qa_build_prompts_v4(cls, question: str, route: str) -> list[str]:
        """V4: Same as v2 but with extra retry prompts for text routes."""
        base = cls._qa_build_prompts_v2(question, route)
        q = cls._qa_sanitize_question(question)
        if route in {"text", "text_name"}:
            base.append(
                f"Return only the exact name/title words visible in the image. No explanation. Question: {q}"
            )
            base.append(q)
        if route == "choice":
            base.append(q)
        return base

    @classmethod
    def _qa_build_prompts_v5(cls, question: str, route: str, context_block: str = "") -> list[str]:
        """V5: Unified prompt with optional YOLO/OCR context hints."""
        q = cls._qa_sanitize_question(question)
        unanswerable_hint = " If the image is too blurry or unclear to answer, say 'unanswerable'."
        prefix = (context_block + "\n\n") if context_block else ""
        return [f"{prefix}Answer in 1 to 3 words.{unanswerable_hint}\nQuestion: {q}"]

    @classmethod
    def _qa_build_prompts_versioned(
        cls, question: str, route: str, version: int, context_block: str = ""
    ) -> list[str]:
        """Dispatch to the right prompt builder by version number."""
        if version <= 1:
            return cls._qa_build_prompts(question, route)
        if version == 2:
            return cls._qa_build_prompts_v2(question, route)
        if version == 3:
            return cls._qa_build_prompts_v3(question, route)
        if version == 4:
            return cls._qa_build_prompts_v4(question, route)
        return cls._qa_build_prompts_v5(question, route, context_block=context_block)

    @classmethod
    def _qa_is_bad_response(cls, text: str, question: str, route: str | None = None) -> bool:
        t = str(text).strip()
        if not t:
            return True
        lowered = t.lower()
        if cls._looks_like_meta_response(t):
            return True
        if any(
            marker in lowered
            for marker in (
                "i can't assist",
                "i cannot assist",
                "i'm sorry",
                "sorry, but",
                "unable to help",
            )
        ):
            return True
        if any(
            marker in lowered
            for marker in (
                "answer with exactly one word",
                "answer with one word only",
                "only output",
                "read visible text carefully",
                "return only the exact visible text",
            )
        ):
            return True
        if "�" in t:
            return True
        if route in {"text", "text_name"} and any(ord(c) > 127 for c in t):
            return True
        if sum(1 for c in t if ord(c) > 127) / max(1, len(t)) > 0.25:
            return True

        tn = cls._qa_normalize_text(t)
        if route in {"text", "text_name"} and tn in {"yes", "no", "maybe", "unknown", ""}:
            return True
        if route == "yes_no" and tn in {"?", "unknown", "not sure"}:
            return True
        if route == "text" and len(t.split()) > 10:
            return True
        qn = cls._qa_normalize_text(question)
        if qn and tn and (tn == qn or tn.startswith(qn[: max(8, len(qn) // 2)])):
            return True
        return False

    @classmethod
    def _qa_canonicalize_response(cls, text: str, route: str, question: str | None = None) -> str:
        raw = str(text).strip()
        if not raw:
            return ""
        lowered = raw.lower()

        if route == "yes_no":
            if lowered in {"y", "yeah", "yep", "true"}:
                return "yes"
            if lowered in {"n", "nope", "false"}:
                return "no"
            yes_match = re.search(r"\byes\b", lowered)
            no_match = re.search(r"\bno\b", lowered)
            yes_idx = yes_match.start() if yes_match else -1
            no_idx = no_match.start() if no_match else -1
            if yes_idx == -1 and no_idx == -1:
                return ""
            if yes_idx == -1:
                return "no"
            if no_idx == -1:
                return "yes"
            return "yes" if yes_idx < no_idx else "no"

        if route == "left_right":
            left_match = re.search(r"\bleft\b", lowered)
            right_match = re.search(r"\bright\b", lowered)
            left_idx = left_match.start() if left_match else -1
            right_idx = right_match.start() if right_match else -1
            if left_idx == -1 and right_idx == -1:
                return ""
            if left_idx == -1:
                return "right"
            if right_idx == -1:
                return "left"
            return "left" if left_idx < right_idx else "right"

        if route == "choice":
            if not question:
                return raw
            options = cls._qa_extract_choice_options(question)
            if options is None:
                return raw
            opt1, opt2 = options
            tnorm = cls._qa_normalize_text(raw)
            o1 = cls._qa_normalize_text(opt1)
            o2 = cls._qa_normalize_text(opt2)
            o1_key = o1.split()[0] if o1 else ""
            o2_key = o2.split()[0] if o2 else ""
            if o1 and (o1 in tnorm or tnorm in o1):
                return o1_key or opt1
            if o2 and (o2 in tnorm or tnorm in o2):
                return o2_key or opt2
            return ""

        if route == "color":
            colors = [c for c in _QA_COLOR_WORDS if re.search(rf"\b{re.escape(c)}\b", lowered)]
            if not colors:
                return ""
            return " ".join(colors[:2])

        if route in {"text", "text_name"}:
            cleaned = raw
            cleaned = re.sub(r"^(yes|no)[,:\s-]+", "", cleaned, flags=re.IGNORECASE).strip()
            cleaned = re.sub(
                r"^(it'?s|it is|this is|that is|the text is)\s+", "", cleaned, flags=re.IGNORECASE
            ).strip()
            return re.sub(r"\s+", " ", cleaned).strip(" .")

        cleaned = raw
        cleaned = re.sub(r"^(it'?s|it is|this is|that is)\s+", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
        return cleaned

    @classmethod
    def _qa_response_score(cls, text: str, route: str, question: str) -> float:
        t = str(text).strip()
        if not t:
            return -100.0
        if cls._qa_is_bad_response(t, question, route):
            return -100.0
        canon = cls._qa_canonicalize_response(t, route, question)
        words = max(1, len(t.split()))
        if route == "yes_no":
            return 100.0 if canon in {"yes", "no"} else -90.0
        if route == "left_right":
            return 100.0 if canon in {"left", "right"} else -90.0
        if route == "choice":
            return 95.0 if bool(canon) else -85.0
        if route == "color":
            return 80.0 if bool(canon) else -80.0
        score = 0.0
        if route == "text_name" and words <= 5:
            score += 20.0
        if route == "text" and words <= 8:
            score += 15.0
        if route == "open" and words <= 20:
            score += 10.0
        score += min(10.0, len(t) / 20.0)
        return score

    def _qa_reset_vlm_context(self) -> None:
        backend = getattr(self._vlm_model, "_vlm", None)
        clear_ctx = getattr(backend, "clear_context", None) if backend is not None else None
        if callable(clear_ctx):
            try:
                clear_ctx()
            except Exception:
                pass

    def _qa_ask_vlm(self, frame_rgb: np.ndarray, prompt: str) -> str:
        if self._vlm_model is None:
            return ""
        preproc = self.config.enable_preprocessing
        clahe = self.config.clahe_clip_limit
        sharpen = self.config.sharpen_strength
        ask = getattr(self._vlm_model, "ask", None)
        if callable(ask):
            try:
                return str(
                    ask(
                        frame_rgb,
                        prompt,
                        enable_preprocessing=preproc,
                        clahe_clip_limit=clahe,
                        sharpen_strength=sharpen,
                    )
                ).strip()
            except TypeError:
                # Fallback for VLM implementations without preprocessing params
                return str(ask(frame_rgb, prompt)).strip()
            except Exception as exc:
                log.warning("VLM ask failed: %s", exc)
                return ""
        describe = getattr(self._vlm_model, "describe", None)
        if callable(describe):
            try:
                return str(describe(frame_rgb)).strip()
            except Exception as exc:
                log.warning("VLM describe failed: %s", exc)
        return ""

    def _qa_simulate_answer(self, route: str, question: str, frame_rgb: np.ndarray) -> str:
        if route in {"text", "text_name"}:
            return self.read_text(frame_rgb=frame_rgb)
        if route == "yes_no":
            return "no"
        if route == "left_right":
            return "left"
        if route == "choice":
            options = self._qa_extract_choice_options(question)
            if options is not None:
                return options[0]
            return "unknown"
        if route == "color":
            return "unknown"
        return self.describe_scene(frame_rgb=frame_rgb)
