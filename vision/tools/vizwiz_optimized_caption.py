#!/usr/bin/env python3
"""
VizWiz optimized captioning utility.

Defaults:
- no OCR hints
- fallback mode = safe
- strips meta prefix like "Describe the image:" when it appears

Usage:
  # single image
  python tools/vizwiz_optimized_caption.py caption --image /path/to/img.jpg

  # eval on VizWiz parquet + caption annotations
  python tools/vizwiz_optimized_caption.py eval \
    --parquet data/raw/external/vizwiz_vqa \
    --annotations data/raw/external/vizwiz_caption/annotations/val.json \
    --max-samples 200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

VISION_ROOT = Path(__file__).resolve().parent.parent
ORCHESTRATION_ROOT = VISION_ROOT.parent / "orchestration"
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))
if str(ORCHESTRATION_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCHESTRATION_ROOT))

SYS_DIST_PACKAGES = Path("/usr/lib/python3/dist-packages")
if SYS_DIST_PACKAGES.exists() and str(SYS_DIST_PACKAGES) not in sys.path:
    sys.path.append(str(SYS_DIST_PACKAGES))

from pipeline.smart_path import SmartPath, SmartPathConfig

YOLO_TOKEN = "[[YOLO_SECTION]]"
OCR_TOKEN = "[[OCR_SECTION]]"
QUALITY_ISSUE_SENTENCE = "Quality issues are too severe to recognize visual content."
DEFAULT_HEF_PATH = VISION_ROOT / "models" / "hef" / "qwen2_vl_2b_instruct.hef"
DEFAULT_TEMPLATE = (
    "Provide a precise, objective two-sentence caption for the image.\n"
    "Sentence 1: Describe the primary subject and setting in a single coherent statement.\n"
    "Sentence 2: Describe important visible details, actions, or text.\n"
    "Do not use filler or meta-commentary.\n"
    "Use detected objects only as optional hints; trust the image first.\n\n"
    f"{YOLO_TOKEN}{OCR_TOKEN}"
)

SAFE_FALLBACK_RE = re.compile(r"\b(blurry|unclear|out of frame|too dark|not clear|cannot tell)\b")
AGGRESSIVE_FALLBACK_RE = re.compile(
    r"\b(textured surface|minimalistic|abstract pattern|blank screen|white, textured surface)\b"
)
META_PREFIX_RE = re.compile(r"^\s*(describe\s+(this\s+)?image\s*:\s*)+", flags=re.IGNORECASE)
INSTRUCTION_ECHO_RE = re.compile(
    r"(sentence\s*1|sentence\s*2|describe the primary subject|provide a precise|do not use filler|do not repeat instructions)",
    flags=re.IGNORECASE,
)
VQA_UNCERTAIN_SENTENCE = "I cannot tell from this image."


@dataclass(frozen=True)
class AnnotationMeta:
    image_id: int | None
    text_detected: bool | None
    captions: list[str]


@dataclass
class VizWizSample:
    sample_id: str
    split: str
    source_split: str
    filename: str
    image_bytes: bytes
    captions: list[str]
    question: str = ""
    question_id: str = ""
    image_id: int | None = None
    text_present_bucket: str = "unknown"
    quality_bucket: str = "unknown"
    answerability_label: str = "unknown"
    answerability_source: str = ""
    source_parquet: str = ""


@dataclass
class CaptionResult:
    caption: str
    raw_caption: str
    prompt: str
    latency_ms: float
    fallback_applied: bool
    meta_prefix_caught: bool
    yolo_labels: str
    ocr_text: str
    fallback_candidate: str = ""


def sanitize_template(template: str) -> str:
    text = str(template or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        text = DEFAULT_TEMPLATE
    if YOLO_TOKEN not in text:
        text = text.rstrip() + f"\n{YOLO_TOKEN}"
    if OCR_TOKEN not in text:
        text = text.rstrip() + f"\n{OCR_TOKEN}"
    return text


def _is_reliable_ocr_text(ocr_text: str) -> bool:
    text = str(ocr_text or "").strip().lower()
    if not text:
        return False
    bad_markers = (
        "detected text regions",
        "could not read",
        "cannot read",
        "can't read",
        "unable to read",
        "not readable",
        "no text",
    )
    if any(m in text for m in bad_markers):
        return False
    tokens = [t for t in re.findall(r"[a-z0-9]+", text) if len(t) > 1]
    return len(tokens) >= 2


def materialize_prompt(template: str, yolo_labels: str, ocr_text: str, use_ocr: bool) -> str:
    yolo_section = f"Detected objects: {yolo_labels}\n" if yolo_labels else ""
    if use_ocr and _is_reliable_ocr_text(ocr_text):
        ocr_section = f"Detected text: {ocr_text}\nInclude the detected text in your description.\n"
    else:
        ocr_section = ""
    return template.replace(YOLO_TOKEN, yolo_section).replace(OCR_TOKEN, ocr_section).strip()


def strip_meta_prefix(caption: str) -> tuple[str, bool]:
    raw = str(caption or "").strip()
    cleaned = META_PREFIX_RE.sub("", raw).strip()
    if cleaned:
        return cleaned, cleaned != raw
    return raw, False


def _normalize_question(question: str | None) -> str:
    return " ".join(str(question or "").strip().split())


def _looks_like_instruction_echo(text: str) -> bool:
    cleaned = " ".join(str(text or "").strip().split())
    if not cleaned:
        return True
    return bool(INSTRUCTION_ECHO_RE.search(cleaned))


def _is_uncertain_answer(text: str) -> bool:
    return " ".join(str(text or "").strip().split()).lower() == VQA_UNCERTAIN_SENTENCE.lower()


def build_vqa_prompt(question: str, yolo_labels: str = "", *, strict: bool = False) -> str:
    yolo_line = f"Optional detected objects hint: {yolo_labels}\n" if yolo_labels else ""
    strict_line = (
        "Return only the final answer sentence. Do not repeat the question or instructions.\n"
        if strict
        else ""
    )
    return (
        "You are answering a blind user's visual question.\n"
        "Use only visual evidence from the image.\n"
        f"{yolo_line}"
        f"Question: {question}\n"
        "Output one short, concrete sentence.\n"
        f"{strict_line}"
        f"If the answer is not visible, output exactly: {VQA_UNCERTAIN_SENTENCE}"
    )


def apply_quality_fallback(
    caption: str,
    prompt: str,
    mode: str,
    *,
    meta_prefix_seen: bool,
) -> tuple[str, bool]:
    mode_norm = str(mode or "safe").strip().lower()
    if mode_norm in {"none", "off", "false", "0"}:
        return caption, False

    text = str(caption or "").strip()
    if not text:
        return QUALITY_ISSUE_SENTENCE, True
    if text == QUALITY_ISSUE_SENTENCE:
        return text, False

    lowered = text.lower()
    no_hints = ("Detected objects:" not in prompt) and ("Detected text:" not in prompt)
    safe_match = bool(SAFE_FALLBACK_RE.search(lowered))
    aggressive_match = bool(AGGRESSIVE_FALLBACK_RE.search(lowered))

    trigger = False
    if mode_norm == "safe":
        trigger = no_hints and (
            safe_match
            or (meta_prefix_seen and any(tok in lowered for tok in ("object", "surface", "screen")))
        )
    elif mode_norm == "aggressive":
        trigger = no_hints and (safe_match or meta_prefix_seen or aggressive_match)

    if trigger:
        return QUALITY_ISSUE_SENTENCE, True
    return text, False


def decode_image_rgb(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode image bytes")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resolve_parquet_files(parquet_input: Path) -> list[Path]:
    p = parquet_input.expanduser().resolve()
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(p.glob("*.parquet"))
        if files:
            return files
    raise FileNotFoundError(f"No parquet files found at: {p}")


def resolve_image_dir(image_input: Path) -> Path:
    p = image_input.expanduser().resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"Image directory not found at: {p}")
    if next(p.glob("*.jpg"), None) is None:
        raise FileNotFoundError(f"No jpg images found at: {p}")
    return p


def _has_parquet_files(data_input: Path) -> bool:
    p = data_input.expanduser().resolve()
    return p.is_file() or (p.is_dir() and next(p.glob("*.parquet"), None) is not None)


def _load_samples_from_image_dir(
    image_dir: Path,
    annotations_path: Path,
    max_samples: int,
    seed: int,
) -> list[VizWizSample]:
    annotation_index = load_annotation_index(annotations_path)
    resolved_image_dir = resolve_image_dir(image_dir)
    filenames = [
        filename for filename in sorted(annotation_index) if (resolved_image_dir / filename).exists()
    ]
    rng = random.Random(seed)
    rng.shuffle(filenames)
    if max_samples > 0:
        filenames = filenames[:max_samples]

    samples: list[VizWizSample] = []
    for filename in filenames:
        ann_meta = annotation_index[filename]
        if not ann_meta.captions:
            continue
        samples.append(
            VizWizSample(
                sample_id=f"adhoc:{filename}",
                split="adhoc",
                source_split=annotations_path.stem,
                filename=filename,
                image_bytes=(resolved_image_dir / filename).read_bytes(),
                captions=ann_meta.captions,
                question="",
                question_id=filename.removesuffix(".jpg"),
                image_id=ann_meta.image_id,
                text_present_bucket=_text_present_bucket(ann_meta.text_detected),
                quality_bucket="unknown",
                answerability_label="unknown",
                answerability_source="caption_annotations",
                source_parquet="",
            )
        )
    return samples


def load_annotation_index(annotations_path: Path) -> dict[str, AnnotationMeta]:
    ann = json.loads(annotations_path.read_text(encoding="utf-8"))
    image_meta: dict[str, dict[str, Any]] = {}
    for image in ann["images"]:
        image_meta[str(image["file_name"])] = {
            "image_id": int(image["id"]),
            "text_detected": image.get("text_detected"),
        }

    filename_to_captions: dict[str, list[str]] = {}
    id_to_filename = {int(x["id"]): str(x["file_name"]) for x in ann["images"]}
    for item in ann["annotations"]:
        cap = str(item.get("caption", "")).strip()
        if not cap:
            continue
        filename = id_to_filename.get(int(item["image_id"]))
        if filename:
            filename_to_captions.setdefault(filename, []).append(cap)

    return {
        filename: AnnotationMeta(
            image_id=meta["image_id"],
            text_detected=meta["text_detected"],
            captions=filename_to_captions.get(filename, []),
        )
        for filename, meta in image_meta.items()
    }


def _normalize_filename_from_row(row: dict[str, Any]) -> tuple[str, str]:
    if "filename" in row:
        filename = str(row["filename"]).strip()
        return filename, filename.removesuffix(".jpg")
    qid = str(row.get("question_id", "")).strip()
    if not qid:
        raise ValueError("Row is missing both filename and question_id.")
    return (qid if qid.lower().endswith(".jpg") else f"{qid}.jpg"), qid


def _text_present_bucket(text_detected: bool | None) -> str:
    if text_detected is True:
        return "text_present"
    if text_detected is False:
        return "no_text"
    return "unknown"


def _classify_answerability(row: dict[str, Any]) -> tuple[str, str]:
    answerable_flag = row.get("answerable")
    if answerable_flag is not None and str(answerable_flag).strip() not in {"", "1", "True", "true"}:
        return "unanswerable", "answerable_flag"

    category = str(row.get("category", "")).strip().lower()
    if category == "unanswerable":
        return "unanswerable", "category"

    answers = [
        str(answer or "").strip().lower()
        for answer in (row.get("answers") or [])
        if str(answer or "").strip()
    ]
    if not answers:
        return "unknown", "missing_answers"

    unanswerable_count = sum(answer == "unanswerable" for answer in answers)
    if unanswerable_count == 0:
        return "answerable", "answers"
    if unanswerable_count / float(len(answers)) >= 0.6:
        return "unanswerable", "answers"
    return "borderline", "answers"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def manifest_sha256(path: Path | None) -> str:
    if path is None:
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_caption_samples(
    parquet_input: Path,
    annotations_path: Path,
    max_samples: int,
    seed: int,
) -> list[VizWizSample]:
    if not _has_parquet_files(parquet_input):
        return _load_samples_from_image_dir(parquet_input, annotations_path, max_samples, seed)

    import pyarrow.parquet as pq

    annotation_index = load_annotation_index(annotations_path)

    all_samples: list[VizWizSample] = []
    for pf in resolve_parquet_files(parquet_input):
        schema_names = set(pq.ParquetFile(pf).schema_arrow.names)
        cols = [
            c
            for c in (
                "filename",
                "question_id",
                "image",
                "question",
                "answers",
                "answerable",
                "category",
            )
            if c in schema_names
        ]
        if "image" not in cols or (("filename" not in cols) and ("question_id" not in cols)):
            continue

        table = pq.read_table(pf, columns=cols)
        for row in table.to_pylist():
            try:
                filename, question_id = _normalize_filename_from_row(row)
            except ValueError:
                continue

            ann_meta = annotation_index.get(filename)
            if ann_meta is None or not ann_meta.captions:
                continue
            image_obj = row.get("image") or {}
            image_bytes = image_obj.get("bytes")
            if not image_bytes:
                continue
            answerability_label, answerability_source = _classify_answerability(row)
            all_samples.append(
                VizWizSample(
                    sample_id=f"adhoc:{filename}",
                    split="adhoc",
                    source_split=annotations_path.stem,
                    filename=filename,
                    image_bytes=image_bytes,
                    captions=ann_meta.captions,
                    question=str(row.get("question", "")).strip(),
                    question_id=question_id,
                    image_id=ann_meta.image_id,
                    text_present_bucket=_text_present_bucket(ann_meta.text_detected),
                    quality_bucket="unknown",
                    answerability_label=answerability_label,
                    answerability_source=answerability_source,
                    source_parquet=pf.name,
                )
            )

    rng = random.Random(seed)
    rng.shuffle(all_samples)
    if max_samples > 0:
        return all_samples[:max_samples]
    return all_samples


def load_caption_samples_from_manifest(
    parquet_input: Path,
    annotations_path: Path,
    manifest_path: Path,
    max_samples: int,
) -> list[VizWizSample]:
    annotation_index = load_annotation_index(annotations_path)
    manifest_rows = _read_jsonl(manifest_path)
    if max_samples > 0:
        manifest_rows = manifest_rows[:max_samples]

    image_bytes_by_filename: dict[str, bytes] = {}
    requested_filenames = {str(row["filename"]) for row in manifest_rows}
    if _has_parquet_files(parquet_input):
        import pyarrow.parquet as pq

        rows_with_source = [row for row in manifest_rows if str(row.get("source_parquet", "")).strip()]
        requested_by_parquet: dict[str, set[str]] = {}
        for row in rows_with_source:
            requested_by_parquet.setdefault(str(row["source_parquet"]).strip(), set()).add(
                str(row["filename"])
            )
        restrict_to_listed_parquets = bool(manifest_rows) and len(rows_with_source) == len(manifest_rows)

        for pf in resolve_parquet_files(parquet_input):
            if restrict_to_listed_parquets and pf.name not in requested_by_parquet:
                continue
            wanted_names = requested_by_parquet.get(pf.name, requested_filenames)
            if not wanted_names:
                continue
            schema_names = set(pq.ParquetFile(pf).schema_arrow.names)
            cols = [c for c in ("filename", "question_id", "image") if c in schema_names]
            if "image" not in cols or (("filename" not in cols) and ("question_id" not in cols)):
                continue
            table = pq.read_table(pf, columns=cols)
            for row in table.to_pylist():
                try:
                    filename, _ = _normalize_filename_from_row(row)
                except ValueError:
                    continue
                if filename not in wanted_names:
                    continue
                image_obj = row.get("image") or {}
                image_bytes = image_obj.get("bytes")
                if image_bytes:
                    image_bytes_by_filename[filename] = image_bytes
    else:
        image_dir = resolve_image_dir(parquet_input)
        for filename in requested_filenames:
            image_path = image_dir / filename
            if image_path.exists():
                image_bytes_by_filename[filename] = image_path.read_bytes()

    samples: list[VizWizSample] = []
    missing: list[str] = []
    for row in manifest_rows:
        filename = str(row["filename"])
        ann_meta = annotation_index.get(filename)
        image_bytes = image_bytes_by_filename.get(filename)
        if ann_meta is None or not ann_meta.captions or not image_bytes:
            missing.append(filename)
            continue
        samples.append(
            VizWizSample(
                sample_id=str(row.get("sample_id") or f"{row.get('split', 'manifest')}:{filename}"),
                split=str(row.get("split", "manifest")),
                source_split=str(row.get("source_split", "")),
                filename=filename,
                image_bytes=image_bytes,
                captions=ann_meta.captions,
                question=str(row.get("question", "")).strip(),
                question_id=str(row.get("question_id", "")).strip(),
                image_id=int(row["image_id"]) if row.get("image_id") is not None else ann_meta.image_id,
                text_present_bucket=str(
                    row.get("text_present_bucket") or _text_present_bucket(ann_meta.text_detected)
                ),
                quality_bucket=str(row.get("quality_bucket") or "unknown"),
                answerability_label=str(
                    row.get("answerability_label") or row.get("answerability_bucket") or "unknown"
                ),
                answerability_source=str(row.get("answerability_source") or "manifest"),
                source_parquet=str(row.get("source_parquet", "")),
            )
        )

    if missing:
        raise RuntimeError(
            f"Manifest references {len(missing)} missing samples; first few: {missing[:5]}"
        )
    return samples


def build_eval_row(
    *,
    idx: int,
    sample: VizWizSample,
    result: CaptionResult,
    policy_id: str,
    ablation_id: str,
    seed: int,
    manifest_hash: str,
    model_id: str,
    prompt_id: str,
    device_id: str,
    created_utc: str,
    use_yolo: bool,
    use_ocr: bool,
) -> dict[str, Any]:
    decision = "abstain" if result.fallback_applied else "speak"
    return {
        "idx": idx,
        "sample_id": sample.sample_id,
        "split": sample.split,
        "source_split": sample.source_split,
        "policy_id": policy_id,
        "ablation_id": ablation_id,
        "seed": seed,
        "image_path": sample.filename,
        "image_id": sample.image_id,
        "question": sample.question,
        "question_id": sample.question_id,
        "answerability_label": sample.answerability_label,
        "answerability_source": sample.answerability_source,
        "caption": result.caption,
        "raw_caption": result.raw_caption,
        "decision": decision,
        "uncertainty_score": None,
        "detector_score": None,
        "hallucination_flag": None,
        "critical_hallucination_flag": None,
        "fallback_flag": bool(result.fallback_applied),
        "caption_latency_ms": round(result.latency_ms, 2),
        "policy_overhead_ms": 0.0,
        "end_to_end_latency_ms": round(result.latency_ms, 2),
        "error_code": "",
        "manifest_hash": manifest_hash,
        "model_id": model_id,
        "prompt_id": prompt_id,
        "device_id": device_id,
        "created_utc": created_utc,
        "text_present_bucket": sample.text_present_bucket,
        "quality_bucket": sample.quality_bucket,
        "meta_prefix_caught": bool(result.meta_prefix_caught),
        "yolo_enabled": bool(use_yolo),
        "ocr_enabled": bool(use_ocr),
        "yolo_labels": result.yolo_labels,
        "ocr_text": result.ocr_text,
        "fallback_candidate": result.fallback_candidate,
        "gold": sample.captions[:3],
        "caption_ref_count": len(sample.captions),
        "prompt": result.prompt,
        "source_parquet": sample.source_parquet,
    }


class VizWizOptimizedCaptioner:
    def __init__(
        self,
        *,
        hef_path: Path,
        template: str,
        fallback_mode: str = "safe",
        use_yolo: bool = True,
        use_ocr: bool = False,
    ) -> None:
        self.template = sanitize_template(template)
        self.fallback_mode = str(fallback_mode).strip().lower()
        self.use_yolo = bool(use_yolo)
        self.use_ocr = bool(use_ocr)
        if self.use_yolo and self.use_ocr:
            context_enrichment = "yolo_ocr"
        elif self.use_yolo:
            context_enrichment = "yolo"
        elif self.use_ocr:
            context_enrichment = "ocr"
        else:
            context_enrichment = "none"
        self.smart = SmartPath(
            config=SmartPathConfig(
                simulate=False,
                hef_dir=hef_path.expanduser().resolve().parent,
                vlm_hef_path=hef_path.expanduser().resolve(),
                qa_profile="latency",
                media_frame_step=1,
                loop_video=False,
                prompt_version=6,
                force_route="open",
                context_enrichment=context_enrichment,
            )
        )
        self.smart._ensure_hardware_models()
        if self.smart._vlm_model is None:
            raise RuntimeError("Qwen2-VL model was not initialized")

    def close(self) -> None:
        self.smart.close()

    def _clear_context(self) -> None:
        clear_context = getattr(getattr(self.smart._vlm_model, "_vlm", None), "clear_context", None)
        if callable(clear_context):
            clear_context()

    def _ask_once(self, frame_rgb: np.ndarray, prompt: str) -> str:
        try:
            return str(self.smart._vlm_model.ask(frame_rgb, prompt)).strip()
        finally:
            self._clear_context()

    def _answer_question(
        self,
        frame_rgb: np.ndarray,
        question: str,
        yolo_labels: str,
    ) -> tuple[str, str, str, bool, str]:
        prompt = build_vqa_prompt(question, yolo_labels=yolo_labels, strict=False)
        raw = self._ask_once(frame_rgb, prompt)
        cleaned, _ = strip_meta_prefix(raw)
        if not _looks_like_instruction_echo(cleaned):
            if _is_uncertain_answer(cleaned):
                candidate = f"I can see: {yolo_labels}." if yolo_labels else ""
                return prompt, VQA_UNCERTAIN_SENTENCE, raw, True, candidate
            return prompt, cleaned, raw, False, ""

        retry_prompt = build_vqa_prompt(question, yolo_labels=yolo_labels, strict=True)
        retry_raw = self._ask_once(frame_rgb, retry_prompt)
        retry_cleaned, _ = strip_meta_prefix(retry_raw)
        if not _looks_like_instruction_echo(retry_cleaned):
            if _is_uncertain_answer(retry_cleaned):
                candidate = f"I can see: {yolo_labels}." if yolo_labels else ""
                return retry_prompt, VQA_UNCERTAIN_SENTENCE, retry_raw, True, candidate
            return retry_prompt, retry_cleaned, retry_raw, False, ""

        candidate = " ".join(str(retry_cleaned or "").strip().split())
        if not candidate or _looks_like_instruction_echo(candidate):
            candidate = " ".join(str(cleaned or "").strip().split())
        if (not candidate or _looks_like_instruction_echo(candidate)) and yolo_labels:
            candidate = f"I can see: {yolo_labels}."
        if _looks_like_instruction_echo(candidate):
            candidate = ""
        return retry_prompt, VQA_UNCERTAIN_SENTENCE, (retry_raw or raw), True, candidate

    def caption_frame(
        self,
        frame_rgb: np.ndarray,
        transcript_hint: str | None = None,
        *,
        use_yolo: bool | None = None,
        use_ocr: bool | None = None,
    ) -> CaptionResult:
        local_use_yolo = self.use_yolo if use_yolo is None else bool(use_yolo)
        local_use_ocr = self.use_ocr if use_ocr is None else bool(use_ocr)

        if local_use_yolo:
            detections = self.smart._collect_detections(frame_rgb)
            yolo_labels = self.smart._format_yolo_context(detections)
        else:
            yolo_labels = ""
        ocr_text = self.smart._extract_ocr_context(frame_rgb) if local_use_ocr else ""
        question = _normalize_question(transcript_hint)

        t0 = time.perf_counter()
        if question:
            prompt, answer, raw_caption, fallback_applied, fallback_candidate = self._answer_question(
                frame_rgb,
                question,
                yolo_labels,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return CaptionResult(
                caption=answer,
                raw_caption=raw_caption,
                prompt=prompt,
                latency_ms=latency_ms,
                fallback_applied=fallback_applied,
                meta_prefix_caught=False,
                yolo_labels=yolo_labels,
                ocr_text=ocr_text,
                fallback_candidate=fallback_candidate,
            )

        base_prompt = materialize_prompt(self.template, yolo_labels, ocr_text, local_use_ocr)
        raw_caption = self._ask_once(frame_rgb, base_prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        cleaned_caption, meta_prefix_caught = strip_meta_prefix(raw_caption)
        final_caption, fallback_applied = apply_quality_fallback(
            cleaned_caption,
            base_prompt,
            self.fallback_mode,
            meta_prefix_seen=meta_prefix_caught,
        )
        fallback_candidate = ""
        if fallback_applied:
            fallback_candidate = " ".join(str(cleaned_caption or "").strip().split())
            if fallback_candidate == final_caption:
                fallback_candidate = ""

        return CaptionResult(
            caption=final_caption,
            raw_caption=raw_caption,
            prompt=base_prompt,
            latency_ms=latency_ms,
            fallback_applied=fallback_applied,
            meta_prefix_caught=meta_prefix_caught,
            yolo_labels=yolo_labels,
            ocr_text=ocr_text,
            fallback_candidate=fallback_candidate,
        )

    def caption_image_path(self, image_path: Path, transcript_hint: str | None = None) -> CaptionResult:
        bgr = cv2.imread(str(image_path.expanduser().resolve()), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {image_path}")
        frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.caption_frame(frame_rgb, transcript_hint=transcript_hint)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VizWiz optimized caption helper")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--hef", type=Path, default=DEFAULT_HEF_PATH)
        p.add_argument("--template-file", type=Path, default=None, help="Optional prompt template file")
        p.add_argument(
            "--mode",
            type=str,
            choices=("safe", "aggressive", "none"),
            default="safe",
            help="Fallback mode (default: safe).",
        )
        p.add_argument("--no-yolo", action="store_true", help="Disable YOLO object hints.")
        p.add_argument("--use-ocr", action="store_true", help="Enable OCR hints (default: disabled).")

    cap = sub.add_parser("caption", help="Caption one image")
    add_common_args(cap)
    cap.add_argument("--image", type=Path, required=True)
    cap.add_argument("--json", action="store_true", help="Print JSON result")

    ev = sub.add_parser("eval", help="Run CIDEr eval on a VizWiz split")
    add_common_args(ev)
    ev.add_argument("--parquet", type=Path, required=True, help="Parquet file or directory")
    ev.add_argument("--annotations", type=Path, required=True, help="Caption annotations json")
    ev.add_argument("--manifest", type=Path, default=None, help="Optional locked manifest JSONL")
    ev.add_argument("--max-samples", type=int, default=200)
    ev.add_argument("--seed", type=int, default=42)
    ev.add_argument("--warmup", type=int, default=1)
    ev.add_argument("--out-dir", type=Path, default=None)
    ev.add_argument("--policy-id", type=str, default="baseline_caption")
    ev.add_argument("--ablation-id", type=str, default="A0_base")
    ev.add_argument("--device-id", type=str, default="rpi5_hailo10h")

    return parser.parse_args()


def eval_mode(args: argparse.Namespace) -> int:
    template = (
        sanitize_template(args.template_file.read_text(encoding="utf-8"))
        if args.template_file is not None
        else DEFAULT_TEMPLATE
    )
    manifest_path = args.manifest.expanduser().resolve() if args.manifest is not None else None
    if manifest_path is not None:
        samples = load_caption_samples_from_manifest(
            parquet_input=args.parquet,
            annotations_path=args.annotations,
            manifest_path=manifest_path,
            max_samples=int(args.max_samples),
        )
    else:
        samples = load_caption_samples(
            parquet_input=args.parquet,
            annotations_path=args.annotations,
            max_samples=int(args.max_samples),
            seed=int(args.seed),
        )
    if not samples:
        raise RuntimeError("No samples loaded for evaluation.")

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or (VISION_ROOT / "checkpoints" / f"vizwiz_optimized_caption_eval_{ts}")
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    refs: list[list[str]] = []
    preds: list[str] = []
    rows: list[dict[str, Any]] = []
    latency_sum = 0.0
    latency_values: list[float] = []
    fallback_count = 0
    meta_prefix_count = 0
    created_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    prompt_id = (
        args.template_file.name if args.template_file is not None else "vizwiz_default_template_v1"
    )
    model_id = args.hef.name
    current_manifest_hash = manifest_sha256(manifest_path)

    cap = VizWizOptimizedCaptioner(
        hef_path=args.hef,
        template=template,
        fallback_mode=args.mode,
        use_yolo=(not bool(args.no_yolo)),
        use_ocr=bool(args.use_ocr),
    )
    try:
        for s in samples[: max(0, int(args.warmup))]:
            _ = cap.caption_frame(decode_image_rgb(s.image_bytes))

        for i, s in enumerate(samples, start=1):
            frame_rgb = decode_image_rgb(s.image_bytes)
            result = cap.caption_frame(frame_rgb)
            preds.append(result.caption)
            refs.append(s.captions)
            latency_sum += result.latency_ms
            latency_values.append(result.latency_ms)
            fallback_count += int(result.fallback_applied)
            meta_prefix_count += int(result.meta_prefix_caught)
            rows.append(
                build_eval_row(
                    idx=i - 1,
                    sample=s,
                    result=result,
                    policy_id=str(args.policy_id),
                    ablation_id=str(args.ablation_id),
                    seed=int(args.seed),
                    manifest_hash=current_manifest_hash,
                    model_id=model_id,
                    prompt_id=prompt_id,
                    device_id=str(args.device_id),
                    created_utc=created_utc,
                    use_yolo=(not bool(args.no_yolo)),
                    use_ocr=bool(args.use_ocr),
                )
            )
            if i % 10 == 0 or i == len(samples):
                print(f"[eval] {i}/{len(samples)}", flush=True)
    finally:
        cap.close()

    gts = {i: refs[i] for i in range(len(refs))}
    res = {i: [preds[i]] for i in range(len(preds))}
    from pycocoevalcap.cider.cider import Cider

    cider, _ = Cider().compute_score(gts, res)

    summary = {
        "n_samples": len(samples),
        "cider": round(float(cider), 4),
        "avg_latency_ms": round(float(latency_sum / max(1, len(samples))), 1),
        "p50_latency_ms": round(float(np.percentile(latency_values, 50)), 1),
        "p95_latency_ms": round(float(np.percentile(latency_values, 95)), 1),
        "fallback_mode": str(args.mode),
        "use_yolo": (not bool(args.no_yolo)),
        "use_ocr": bool(args.use_ocr),
        "fallback_applied_count": int(fallback_count),
        "meta_prefix_caught_count": int(meta_prefix_count),
        "policy_id": str(args.policy_id),
        "ablation_id": str(args.ablation_id),
        "prompt_id": prompt_id,
        "model_id": model_id,
        "device_id": str(args.device_id),
        "manifest_path": str(manifest_path) if manifest_path is not None else "",
        "manifest_hash": current_manifest_hash,
        "split_counts": {
            key: sum(1 for sample in samples if sample.split == key)
            for key in sorted({sample.split for sample in samples})
        },
        "created_utc": created_utc,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"[done] out_dir={out_dir}")
    return 0


def caption_mode(args: argparse.Namespace) -> int:
    template = (
        sanitize_template(args.template_file.read_text(encoding="utf-8"))
        if args.template_file is not None
        else DEFAULT_TEMPLATE
    )
    cap = VizWizOptimizedCaptioner(
        hef_path=args.hef,
        template=template,
        fallback_mode=args.mode,
        use_yolo=(not bool(args.no_yolo)),
        use_ocr=bool(args.use_ocr),
    )
    try:
        result = cap.caption_image_path(args.image)
    finally:
        cap.close()

    payload = {
        "image": str(args.image),
        "caption": result.caption,
        "raw_caption": result.raw_caption,
        "fallback_mode": str(args.mode),
        "fallback_applied": bool(result.fallback_applied),
        "meta_prefix_caught": bool(result.meta_prefix_caught),
        "latency_ms": round(result.latency_ms, 2),
        "use_yolo": (not bool(args.no_yolo)),
        "use_ocr": bool(args.use_ocr),
        "yolo_labels": result.yolo_labels,
        "ocr_text": result.ocr_text,
        "prompt": result.prompt,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(payload["caption"])
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "caption":
        return caption_mode(args)
    if args.command == "eval":
        return eval_mode(args)
    raise RuntimeError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
