"""
Direct visual QA backend handlers.

Direct visual QA execution is command-triggered and optimized for media-first testing:
  - image/video file inputs today
  - camera-fed frames later (via ingest_frame)
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from orchestration.pipeline.face_db import FaceDB
from orchestration.pipeline.yolo_postprocess import COCO_80_LABELS

log = logging.getLogger(__name__)
CODE_ROOT = Path(__file__).resolve().parents[1]

DIRECT_QA_REQUIRED_HEFS = ("yolov11n.hef",)
VLM_HEF_CANDIDATES = ("qwen2_vl_2b_instruct.hef", "Qwen2-VL-2B-Instruct.hef")
OCR_DET_HEF_CANDIDATES = ("ocr_det.hef",)
OCR_REC_HEF_CANDIDATES = ("ocr.hef",)
SIGLIP2_DEFAULT_IMAGE_HEF = Path(
    "/usr/local/hailo/resources/models/hailo10h/siglip2_b_32_256_image_encoder.hef"
)
SIGLIP2_DEFAULT_PHRASE_BANK = CODE_ROOT / "models" / "siglip2_visual_phrase_bank_assistive.json"
SIGLIP2_DEFAULT_EMBEDDINGS = (
    CODE_ROOT / "models" / "siglip2_b_32_256_visual_phrase_bank_assistive_embeddings.npy"
)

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
SigLIPFactory = Callable[[Any, Path], Any]


@dataclass
class DirectQABackendConfig:
    simulate: bool = True
    hef_dir: Path | None = None
    vlm_hef_path: Path | None = None
    qa_profile: str = "latency"
    qa_policy: str = "A"
    force_answer: bool = False
    enable_yolo: bool = False
    enable_ocr: bool = False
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
    # Legacy compatibility field; direct-QA mode ignores route overrides.
    force_route: str | None = None
    # Context enrichment: "none" | "yolo" | "ocr" | "yolo_ocr"
    context_enrichment: str = "none"
    siglip_image_hef_path: Path | None = SIGLIP2_DEFAULT_IMAGE_HEF
    siglip_phrase_bank_path: Path | None = SIGLIP2_DEFAULT_PHRASE_BANK
    siglip_embeddings_path: Path | None = SIGLIP2_DEFAULT_EMBEDDINGS
    siglip_top_k: int = 5


@dataclass
class DirectQAResult:
    answer: str
    route: str
    attempts: int
    latency_ms: float
    context_block: str = ""
    model_setup_latency_ms: float = 0.0
    vlm_latency_ms: float = 0.0
    yolo_latency_ms: float = 0.0
    ocr_latency_ms: float = 0.0
    total_pipeline_latency_ms: float = 0.0
    yolo_objects: list[str] | None = None
    ocr_text: str = ""
    siglip_latency_ms: float = 0.0
    siglip_cues: list[str] | None = None


class DirectQABackend:
    def __init__(
        self,
        config: DirectQABackendConfig | None = None,
        labels: Sequence[str] | None = None,
        device_factory: DeviceFactory | None = None,
        yolo_factory: YoloFactory | None = None,
        vlm_factory: VLMFactory | None = None,
        ocr_factory: OCRFactory | None = None,
        siglip_factory: SigLIPFactory | None = None,
    ) -> None:
        self.config = config or DirectQABackendConfig()
        self._labels = list(labels) if labels is not None else COCO_80_LABELS
        self._labels_lower = {label.lower() for label in self._labels}

        default_faces_dir = CODE_ROOT / "models" / "faces"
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
        self._siglip_factory = siglip_factory

        self._device: Any | None = None
        self._yolo_model: Any | None = None
        self._vlm_model: Any | None = None
        self._ocr_pipeline: Any | None = None
        self._siglip_model: Any | None = None
        self._siglip_phrases: list[str] | None = None
        self._siglip_embeddings: np.ndarray | None = None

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
        for hef_name in DIRECT_QA_REQUIRED_HEFS if self._needs_yolo() else ():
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
    ) -> DirectQAResult:
        total_t0 = time.perf_counter()
        question_clean = self._qa_sanitize_question(question)
        if not question_clean:
            return DirectQAResult(
                answer="",
                route="direct",
                attempts=0,
                latency_ms=0.0,
                total_pipeline_latency_ms=0.0,
                yolo_objects=[],
                ocr_text="",
                siglip_cues=[],
            )

        frame = self._resolve_frame(frame_rgb)
        if frame is None:
            return DirectQAResult(
                answer="No frame available. Set --smart-media to an image or video path.",
                route="direct",
                attempts=0,
                latency_ms=0.0,
                total_pipeline_latency_ms=0.0,
                yolo_objects=[],
                ocr_text="",
                siglip_cues=[],
            )
        route = "direct"

        if self.config.simulate:
            t0 = time.perf_counter()
            simulated = self.describe_scene(frame_rgb=frame)
            return DirectQAResult(
                answer=simulated,
                route=route,
                attempts=1,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                model_setup_latency_ms=0.0,
                total_pipeline_latency_ms=(time.perf_counter() - total_t0) * 1000.0,
                yolo_objects=[],
                ocr_text="",
                siglip_cues=[],
            )

        setup_t0 = time.perf_counter()
        try:
            self._ensure_hardware_models()
        except Exception as exc:
            setup_latency_ms = (time.perf_counter() - setup_t0) * 1000.0
            return DirectQAResult(
                answer=f"Smart-path hardware initialization failed: {exc}",
                route=route,
                attempts=0,
                latency_ms=0.0,
                model_setup_latency_ms=setup_latency_ms,
                total_pipeline_latency_ms=(time.perf_counter() - total_t0) * 1000.0,
                yolo_objects=[],
                ocr_text="",
                siglip_cues=[],
            )
        setup_latency_ms = (time.perf_counter() - setup_t0) * 1000.0

        qa_policy = str(self.config.qa_policy or "A").strip().upper()
        policy_context = None
        yolo_latency_ms = 0.0
        ocr_latency_ms = 0.0
        siglip_latency_ms = 0.0
        yolo_objects: list[str] = []
        ocr_text = ""
        siglip_cues: list[str] = []
        if qa_policy == "B":
            policy_context, yolo_latency_ms, yolo_objects = self._prepare_policy_b_context(frame)
        elif qa_policy == "C":
            policy_context, ocr_latency_ms, ocr_text = self._prepare_policy_c_context(frame)
        elif qa_policy == "D":
            policy_context, siglip_latency_ms, siglip_cues = self._prepare_policy_d_context(frame)
        self._qa_reset_vlm_context()
        vlm_t0 = time.perf_counter()
        best_text = self._qa_ask_vlm(frame, question_clean, policy_context=policy_context).strip()
        vlm_latency_ms = (time.perf_counter() - vlm_t0) * 1000.0
        latency_ms = vlm_latency_ms

        return DirectQAResult(
            answer=best_text.strip(),
            route=route,
            attempts=1,
            latency_ms=latency_ms,
            context_block="",
            model_setup_latency_ms=setup_latency_ms,
            vlm_latency_ms=vlm_latency_ms,
            yolo_latency_ms=yolo_latency_ms,
            ocr_latency_ms=ocr_latency_ms,
            total_pipeline_latency_ms=(time.perf_counter() - total_t0) * 1000.0,
            yolo_objects=yolo_objects,
            ocr_text=ocr_text,
            siglip_latency_ms=siglip_latency_ms,
            siglip_cues=siglip_cues,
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
        self._close_resource(self._siglip_model)
        self._close_resource(self._ocr_pipeline)
        self._close_resource(self._vlm_model)
        self._close_resource(self._yolo_model)
        self._siglip_model = None
        self._ocr_pipeline = None
        self._vlm_model = None
        self._yolo_model = None
        self._siglip_phrases = None
        self._siglip_embeddings = None
        self._device = None

    def _ensure_hardware_factories(self) -> None:
        if (
            self._device_factory is not None
            and self._yolo_factory is not None
            and self._vlm_factory is not None
            and self._ocr_factory is not None
            and self._siglip_factory is not None
        ):
            return

        try:
            from .hailo_models import (
                OCRPipeline,
                Qwen2VLModel,
                SharedHailoDevice,
                SigLIP2ImageEncoderModel,
                YoloV11nModel,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Hardware mode requires Hailo runtime wrappers. Run with --mode simulate if unavailable."
            ) from exc

        self._device_factory = self._device_factory or SharedHailoDevice
        self._yolo_factory = self._yolo_factory or YoloV11nModel
        self._vlm_factory = self._vlm_factory or Qwen2VLModel
        self._ocr_factory = self._ocr_factory or OCRPipeline
        self._siglip_factory = self._siglip_factory or SigLIP2ImageEncoderModel

    def _ensure_hardware_models(self) -> None:
        if self.config.simulate:
            return
        if self.config.hef_dir is None:
            raise RuntimeError("DirectQABackendConfig.hef_dir is required in hardware mode.")

        self._ensure_hardware_factories()
        assert self._device_factory is not None
        assert self._yolo_factory is not None
        assert self._vlm_factory is not None
        assert self._ocr_factory is not None
        assert self._siglip_factory is not None

        if self._device is None:
            self._device = self._device_factory()

        if self._needs_yolo() and self._yolo_model is None:
            yolo_hef = self.config.hef_dir / DIRECT_QA_REQUIRED_HEFS[0]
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
                    raise RuntimeError("Failed to load Qwen2-VL") from exc
            else:
                raise FileNotFoundError("No Qwen2-VL model in the HEF directory")

        if self._needs_ocr() and self._ocr_pipeline is None:
            ocr_det_hef = self._pick_existing_hef(OCR_DET_HEF_CANDIDATES)
            ocr_rec_hef = self._pick_existing_hef(OCR_REC_HEF_CANDIDATES)
            if ocr_det_hef is not None and ocr_rec_hef is not None:
                try:
                    self._ocr_pipeline = self._ocr_factory(self._device, ocr_det_hef, ocr_rec_hef)
                except Exception as exc:
                    raise RuntimeError("Failed to load OCR models") from exc
            else:
                raise FileNotFoundError("OCR requires ocr_det.hef and ocr.hef")

        if self._needs_siglip() and self._siglip_model is None:
            siglip_hef = self.config.siglip_image_hef_path
            if siglip_hef is None:
                raise RuntimeError("Policy D requires a SigLIP2 image encoder HEF path.")
            siglip_hef = siglip_hef.expanduser().resolve()
            if not siglip_hef.exists():
                raise RuntimeError(f"Policy D SigLIP2 HEF not found: {siglip_hef}")
            self._siglip_model = self._siglip_factory(self._device, siglip_hef)
            self._load_siglip_bank()

    def _needs_yolo(self) -> bool:
        ce = str(self.config.context_enrichment or "none").strip().lower()
        qa_policy = str(self.config.qa_policy or "A").strip().upper()
        return bool(self.config.enable_yolo or qa_policy == "B" or ce in {"yolo", "yolo_ocr"})

    def _needs_ocr(self) -> bool:
        ce = str(self.config.context_enrichment or "none").strip().lower()
        qa_policy = str(self.config.qa_policy or "A").strip().upper()
        return bool(
            self.config.enable_ocr
            or qa_policy == "C"
            or self.config.use_ocr_first_text
            or ce in {"ocr", "yolo_ocr"}
        )

    def _needs_siglip(self) -> bool:
        qa_policy = str(self.config.qa_policy or "A").strip().upper()
        return qa_policy == "D"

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
        if len(tokens) < 2:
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

    def _build_policy_b_context(self, frame_rgb: np.ndarray) -> dict[str, str]:
        objects_text = ""
        text_text = ""
        if self._yolo_model is not None:
            detections = self._collect_detections(frame_rgb)
            objects_text = self._format_yolo_context(detections)
        if self._ocr_pipeline is not None:
            text_text = self._extract_ocr_context(frame_rgb)
        return {
            "objects": objects_text,
            "text": text_text,
        }

    def _prepare_policy_b_context(
        self, frame_rgb: np.ndarray
    ) -> tuple[dict[str, str], float, list[str]]:
        yolo_latency_ms = 0.0
        detections: list[dict[str, Any]] = []
        objects_text = ""

        if self._yolo_model is not None:
            t0 = time.perf_counter()
            detections = self._collect_detections(frame_rgb)
            yolo_latency_ms = (time.perf_counter() - t0) * 1000.0
            objects_text = self._format_yolo_context(detections)

        yolo_objects = [det["label"] for det in detections]
        return (
            {"objects": objects_text},
            yolo_latency_ms,
            yolo_objects,
        )

    def _prepare_policy_c_context(
        self,
        frame_rgb: np.ndarray,
    ) -> tuple[dict[str, str], float, str]:
        if self._ocr_pipeline is None:
            return ({"text": ""}, 0.0, "")
        t0 = time.perf_counter()
        text = self._extract_ocr_context(frame_rgb)
        ocr_latency_ms = (time.perf_counter() - t0) * 1000.0
        return ({"text": text}, ocr_latency_ms, text)

    def _prepare_policy_d_context(
        self,
        frame_rgb: np.ndarray,
    ) -> tuple[dict[str, str], float, list[str]]:
        if self._siglip_model is None:
            return ({"cues": ""}, 0.0, [])
        t0 = time.perf_counter()
        cues = self._retrieve_siglip_cues(frame_rgb)
        siglip_latency_ms = (time.perf_counter() - t0) * 1000.0
        return ({"cues": ", ".join(cues)}, siglip_latency_ms, cues)

    def _load_siglip_bank(self) -> None:
        if self._siglip_phrases is not None and self._siglip_embeddings is not None:
            return

        phrases_path = self.config.siglip_phrase_bank_path
        embeddings_path = self.config.siglip_embeddings_path
        if phrases_path is None or embeddings_path is None:
            raise RuntimeError("Policy D requires both a SigLIP2 phrase bank and embedding matrix.")
        phrases_path = phrases_path.expanduser().resolve()
        embeddings_path = embeddings_path.expanduser().resolve()
        if not phrases_path.exists():
            raise RuntimeError(f"Policy C phrase bank not found: {phrases_path}")
        if not embeddings_path.exists():
            raise RuntimeError(f"Policy C embedding matrix not found: {embeddings_path}")

        phrases = json.loads(phrases_path.read_text(encoding="utf-8"))
        if not isinstance(phrases, list) or not all(isinstance(item, str) for item in phrases):
            raise RuntimeError(f"Invalid SigLIP2 phrase bank format: {phrases_path}")
        embeddings = np.asarray(np.load(embeddings_path), dtype=np.float32)
        if embeddings.ndim != 2:
            raise RuntimeError(f"Invalid SigLIP2 embedding shape: {embeddings.shape}")
        if embeddings.shape[0] != len(phrases):
            raise RuntimeError(
                f"SigLIP2 phrase/embedding count mismatch: {len(phrases)} phrases vs {embeddings.shape[0]} rows"
            )
        if any(not str(item).strip() for item in phrases):
            raise RuntimeError("SigLIP2 phrase bank contains blank phrases.")

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms <= 1e-8, 1.0, norms)
        self._siglip_phrases = [str(item).strip() for item in phrases]
        self._siglip_embeddings = (embeddings / norms).astype(np.float32)

    def _retrieve_siglip_cues(self, frame_rgb: np.ndarray) -> list[str]:
        if self._siglip_model is None:
            return []
        self._load_siglip_bank()
        assert self._siglip_phrases is not None
        assert self._siglip_embeddings is not None
        image_embedding = np.asarray(
            self._siglip_model.infer_embedding(
                frame_rgb,
                enable_preprocessing=self.config.enable_preprocessing,
                clahe_clip_limit=self.config.clahe_clip_limit,
                sharpen_strength=self.config.sharpen_strength,
            ),
            dtype=np.float32,
        ).reshape(-1)
        if image_embedding.size != self._siglip_embeddings.shape[1]:
            raise RuntimeError(
                f"SigLIP2 image embedding dim mismatch: {image_embedding.size} vs {self._siglip_embeddings.shape[1]}"
            )

        scores = self._siglip_embeddings @ image_embedding
        top_k = max(1, int(self.config.siglip_top_k))
        top_indices = np.argsort(scores)[::-1][: max(top_k * 2, top_k)]
        cues: list[str] = []
        seen: set[str] = set()
        for idx in top_indices.tolist():
            phrase = self._siglip_phrases[int(idx)]
            key = phrase.lower()
            if key in seen:
                continue
            seen.add(key)
            cues.append(phrase)
            if len(cues) >= top_k:
                break
        return cues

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

    def _qa_reset_vlm_context(self) -> None:
        backend = getattr(self._vlm_model, "_vlm", None)
        clear_ctx = getattr(backend, "clear_context", None) if backend is not None else None
        if callable(clear_ctx):
            try:
                clear_ctx()
            except Exception:
                pass

    def _qa_ask_vlm(
        self, frame_rgb: np.ndarray, prompt: str, policy_context: dict[str, str] | None = None
    ) -> str:
        if self._vlm_model is None:
            return ""
        preproc = self.config.enable_preprocessing
        clahe = self.config.clahe_clip_limit
        sharpen = self.config.sharpen_strength
        qa_policy = str(self.config.qa_policy or "A").strip().upper()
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
                        qa_policy=qa_policy,
                        force_answer=bool(self.config.force_answer),
                        policy_context=policy_context,
                    )
                ).strip()
            except TypeError:
                # Fallback for VLM implementations without preprocessing params
                return str(ask(frame_rgb, prompt)).strip()
            except Exception as exc:
                raise RuntimeError("Vision model inference failed") from exc
        describe = getattr(self._vlm_model, "describe", None)
        if callable(describe):
            try:
                return str(describe(frame_rgb)).strip()
            except Exception as exc:
                log.warning("VLM describe failed: %s", exc)
        return ""
