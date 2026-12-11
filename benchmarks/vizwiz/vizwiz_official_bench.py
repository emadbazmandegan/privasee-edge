#!/usr/bin/env python3
"""
On-device VizWiz VQA benchmark.

Runs Qwen2-VL-2B on the supplied validation shards with:
  - Default config: prompt_version=2, unanswerable heuristic, latency profile
  - Warmup phase (5 samples, excluded from scoring)
  - Per-sample checkpointing (resume-safe via --resume)
  - VizWiz accuracy averaged over ten leave-one-out votes
  - Full per-sample results + aggregate summary

Usage:
  python vizwiz_official_bench.py
  python vizwiz_official_bench.py --resume /path/to/checkpoint_dir
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _bootstrap_import_paths() -> None:
    extra_paths = [
        Path(__file__).resolve().parents[2],
        Path("/usr/lib/python3/dist-packages"),
    ]
    for path in extra_paths:
        if path.exists():
            path_str = str(path)
            if path_str not in sys.path:
                sys.path.append(path_str)


_bootstrap_import_paths()

import pyarrow.parquet as pq

CODE_ROOT = Path(__file__).resolve().parent

from benchmarks.vizwiz.pipeline.direct_qa_backend import (
    SIGLIP2_DEFAULT_EMBEDDINGS,
    SIGLIP2_DEFAULT_PHRASE_BANK,
    DirectQABackend,
    DirectQABackendConfig,
)
from benchmarks.vizwiz.scoring import METRIC, vizwiz_accuracy_single

# ---------------------------------------------------------------------------
# Unanswerable heuristic (Round 2 best config)
# ---------------------------------------------------------------------------

_REFUSAL_PATTERNS = (
    "i don't know",
    "i do not know",
    "i can't tell",
    "i cannot tell",
    "i can't see",
    "i cannot see",
    "i'm not sure",
    "i am not sure",
    "not sure",
    "unsure",
    "i can't determine",
    "i cannot determine",
    "i can't read",
    "i cannot read",
    "it's unclear",
    "it is unclear",
    "not clear",
    "too blurry",
    "cannot be determined",
    "can't be determined",
    "hard to tell",
    "difficult to tell",
    "unable to",
    "not visible",
    "not legible",
    "can't make out",
    "cannot make out",
    "unanswerable",
    "unreadable",
    "illegible",
)

_META_MARKERS = (
    "i am a large language model",
    "i am an ai language model",
    "as a language model",
    "i cannot see",
    "i can't see",
    "cannot view images",
    "can't view images",
    "i can't assist",
    "i cannot assist",
    "i'm sorry",
    "sorry, but",
    "unable to help",
)


def should_mark_unanswerable(text: str, score: float) -> bool:
    t = str(text).strip()
    if not t:
        return True
    lowered = t.lower()
    if any(pat in lowered for pat in _REFUSAL_PATTERNS):
        return True
    if any(marker in lowered for marker in _META_MARKERS):
        return True
    if sum(1 for c in t if ord(c) > 127) / max(1, len(t)) > 0.25:
        return True
    if score < -50.0:
        return True
    return False


def response_score(text: str) -> float:
    t = str(text).strip()
    if not t:
        return -100.0
    lowered = t.lower()
    if any(m in lowered for m in _META_MARKERS):
        return -100.0
    if sum(1 for c in t if ord(c) > 127) / max(1, len(t)) > 0.25:
        return -100.0
    if "�" in t:
        return -100.0
    return 0.0


# ---------------------------------------------------------------------------
# Question text cue proxy (used only for offline subset construction)
# ---------------------------------------------------------------------------


def question_has_text_cues(question: str) -> bool:
    q = str(question or "").lower().strip()
    return any(
        token in q
        for token in (
            "what does",
            "what do",
            "says",
            "say",
            "written",
            "read",
            "text",
            "screen",
            "label",
            "letters",
            "number",
            "message",
            "code",
            "title",
            "name",
            "store",
            "medicine",
            "drink",
        )
    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@dataclass
class VizWizSample:
    idx: int
    question_id: str
    image_id: str
    image_path: str
    question: str
    image_bgr: np.ndarray
    answers: list[str]
    majority_answer: str
    category: str
    answerability_label: str


def majority_vote(answers: list[str]) -> str:
    votes = [a.strip() for a in answers if a and a.strip()]
    if not votes:
        return ""
    return Counter(votes).most_common(1)[0][0]


def decode_image(image_obj: dict[str, Any]) -> np.ndarray | None:
    raw = image_obj.get("bytes") if isinstance(image_obj, dict) else None
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def iter_samples(parquet_dir: Path):
    """Yield VizWizSample one at a time, streaming per-shard to avoid OOM."""
    shard_paths = sorted(parquet_dir.glob("val-*.parquet"))
    if not shard_paths:
        raise FileNotFoundError(f"No val shards found in {parquet_dir}")

    global_idx = 0
    for shard_path in shard_paths:
        print(f"  Streaming {shard_path.name}...", flush=True)
        table = pq.read_table(
            shard_path, columns=["question_id", "question", "answers", "image", "category"]
        )
        rows = table.to_pylist()
        del table  # free parquet memory
        for row in rows:
            question = str(row.get("question", "")).strip()
            qid = str(row.get("question_id", "")).strip()
            answers = list(row.get("answers") or [])
            if not question or not qid or len(answers) != 10:
                raise ValueError(f"Invalid question or answer count for row {global_idx}")
            majority = majority_vote(answers)
            image_obj = row.get("image") or {}
            image_bgr = decode_image(image_obj)
            if image_bgr is None:
                raise ValueError(f"Cannot decode image for question {qid}")
            image_path = str(image_obj.get("path") or "").strip()
            image_id = Path(image_path).stem if image_path else qid
            category = str(row.get("category", "")).strip()
            yield VizWizSample(
                idx=global_idx,
                question_id=qid,
                image_id=image_id,
                image_path=image_path,
                question=question,
                image_bgr=image_bgr,
                answers=answers,
                majority_answer=majority,
                category=category,
                answerability_label="unanswerable"
                if category.lower() == "unanswerable"
                else "answerable",
            )
            global_idx += 1
        del rows  # free shard memory


def count_samples(parquet_dir: Path) -> int:
    """Count total samples across all shards (metadata only, cheap)."""
    shard_paths = sorted(parquet_dir.glob("val-*.parquet"))
    total = 0
    for sp in shard_paths:
        total += pq.read_metadata(sp).num_rows
    return total


# ---------------------------------------------------------------------------
# Checkpoint support
# ---------------------------------------------------------------------------


def load_checkpoint(out_dir: Path) -> list[dict[str, Any]]:
    """Load partial results from a checkpoint file."""
    ckpt = out_dir / "results_partial.jsonl"
    if not ckpt.exists():
        return []
    results = []
    with ckpt.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def append_checkpoint(out_dir: Path, record: dict[str, Any]) -> None:
    """Append one result record to the checkpoint file."""
    ckpt = out_dir / "results_partial.jsonl"
    with ckpt.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def read_cpu_temp_c() -> float | None:
    path = Path("/sys/class/thermal/thermal_zone0/temp")
    if not path.exists():
        return None
    try:
        return round(float(path.read_text().strip()) / 1000.0, 2)
    except Exception:
        return None


def read_npu_temp_c() -> float | None:
    # No stable Hailo temperature interface is exposed on this machine.
    return None


def capture_temperatures() -> dict[str, Any]:
    return {
        "cpu_temp_c": read_cpu_temp_c(),
        "npu_temp_c": read_npu_temp_c(),
        "npu_temp_source": "unavailable",
    }


def run_cmd(args: list[str]) -> str:
    try:
        proc = subprocess.run(args, check=False, capture_output=True, text=True)
    except Exception:
        return ""
    return (proc.stdout or proc.stderr or "").strip()


def parse_fw_identify() -> dict[str, str]:
    text = run_cmd(["hailortcli", "fw-control", "identify"])
    info: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        info[key.strip().lower().replace(" ", "_")] = value.strip()
    return info


def parse_hef_summary(hef_path: Path) -> dict[str, Any]:
    text = run_cmd(["hailortcli", "parse-hef", str(hef_path)])
    lines = text.splitlines()
    info: dict[str, Any] = {
        "hef_path": str(hef_path),
        "hef_parse_excerpt": lines[:20],
        "quantization_note": "compiled HEF with UINT8/UINT16 streams",
    }
    for line in lines:
        if "Compatible for:" in line:
            info["compatible_for"] = line.split(":", 1)[1].strip()
            break
    return info


def get_os_release() -> dict[str, str]:
    info: dict[str, str] = {}
    path = Path("/etc/os-release")
    if not path.exists():
        return info
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        info[key] = value.strip().strip('"')
    return info


def collect_hardware_environment(hef_path: Path) -> dict[str, Any]:
    fw_info = parse_fw_identify()
    device_model = ""
    model_path = Path("/proc/device-tree/model")
    if model_path.exists():
        try:
            device_model = model_path.read_text(encoding="utf-8", errors="ignore").strip("\x00").strip()
        except Exception:
            device_model = ""

    return {
        "device_model": device_model,
        "architecture": platform.machine(),
        "kernel": os.uname().release,
        "os_release": get_os_release(),
        "python_version": sys.version.split()[0],
        "hailort_cli_version": run_cmd(["hailortcli", "--version"]),
        "hailo_fw_identify": fw_info,
        "pi_specs_note": "Raspberry Pi 5 Model B Rev 1.1, 16 GiB RAM, AI HAT+ 2 / Hailo-10H",
        "vlm_model": parse_hef_summary(hef_path),
        "yolo_model": {"hef": "yolov11n.hef"},
        "ocr_engine": {"detector_hef": "ocr_det.hef", "recognizer_hef": "ocr.hef"},
        "siglip2_model": {
            "image_encoder_hef": "/usr/local/hailo/resources/models/hailo10h/siglip2_b_32_256_image_encoder.hef",
            "phrase_bank": str(CODE_ROOT / "models" / "siglip2_visual_phrase_bank_assistive.json"),
            "embedding_matrix": str(
                CODE_ROOT / "models" / "siglip2_b_32_256_visual_phrase_bank_assistive_embeddings.npy"
            ),
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-device VizWiz VQA benchmark")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / Path("vision/data/raw/external/vizwiz_vqa"),
        help="Directory containing val-*.parquet shards",
    )
    parser.add_argument(
        "--hef",
        type=Path,
        default=Path(__file__).resolve().parents[2] / Path("vision/models/hef/qwen2_vl_2b_instruct.hef"),
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--resume", type=Path, default=None, help="Resume from a previous checkpoint directory"
    )
    parser.add_argument(
        "--warmup", type=int, default=5, help="Number of warmup samples (excluded from scoring)"
    )
    parser.add_argument(
        "--prompt-version",
        type=int,
        default=2,
        choices=[1, 2, 3, 4, 5],
        help="Prompt version (default: 2)",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="A",
        choices=["A", "B", "C", "D"],
        help="Prompt policy: A = VLM-only, B = VLM + YOLO, C = VLM + OCR, D = VLM + SigLIP2 retrieval cues",
    )
    parser.add_argument(
        "--siglip-phrase-bank",
        type=Path,
        default=None,
        help="Optional override for Policy D SigLIP2 phrase bank JSON.",
    )
    parser.add_argument(
        "--siglip-embeddings",
        type=Path,
        default=None,
        help="Optional override for Policy D SigLIP2 embedding matrix .npy.",
    )
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.resume and args.out_dir:
        parser.error("Use either --resume or --out-dir")
    return args


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    hef_path = args.hef.expanduser().resolve()

    if not hef_path.exists():
        raise FileNotFoundError(f"HEF not found: {hef_path}")

    run_ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    if args.resume:
        out_dir = args.resume.expanduser().resolve()
    else:
        out_dir = args.out_dir or (CODE_ROOT / "checkpoints" / f"vizwiz_official_{run_ts}")
        out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = str(args.policy or "A").strip().upper()
    feature_flags = {
        "enable_yolo": policy == "B",
        "enable_ocr": policy == "C",
        "enable_siglip2": policy == "D",
    }

    if policy == "D":
        args.siglip_phrase_bank = args.siglip_phrase_bank or SIGLIP2_DEFAULT_PHRASE_BANK
        args.siglip_embeddings = args.siglip_embeddings or SIGLIP2_DEFAULT_EMBEDDINGS
    bank = str(args.siglip_phrase_bank.expanduser().resolve()) if args.siglip_phrase_bank else None
    vectors = str(args.siglip_embeddings.expanduser().resolve()) if args.siglip_embeddings else None
    if args.resume:
        previous = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
        if (
            previous.get("metric") != METRIC
            or previous["config"]["policy"] != policy
            or previous["config"]["prompt_version"] != args.prompt_version
            or previous["config"].get("siglip_phrase_bank") != bank
            or previous["config"].get("siglip_embeddings") != vectors
            or previous["data_dir"] != str(data_dir)
            or previous["hef"] != str(hef_path)
        ):
            raise ValueError(
                "Checkpoint metric, policy, prompt, model or data differs. Start a new run."
            )
    elif (out_dir / "results_partial.jsonl").exists():
        raise FileExistsError("Results already exist. Use --resume or choose a new output directory.")

    # Count samples (metadata only, no image decode)
    n_total = count_samples(data_dir)
    if not n_total:
        raise ValueError(f"No validation samples in {data_dir}")
    print(f"[bench] Total VizWiz samples in run set: {n_total}")

    # Load checkpoint if resuming
    completed_results = load_checkpoint(out_dir) if args.resume else []
    completed_qids = {r["question_id"] for r in completed_results}
    if len(completed_results) != len(completed_qids):
        raise ValueError("Duplicate questions in checkpoint")
    if completed_results:
        print(f"[bench] Resuming: {len(completed_results)} already completed")

    hardware_env = collect_hardware_environment(hef_path)
    start_temps = capture_temperatures()

    # Save run metadata
    metadata = {
        "metric": METRIC,
        "created_utc": datetime.now(UTC).isoformat(),
        "data_dir": str(data_dir),
        "hef": str(hef_path),
        "total_samples": n_total,
        "warmup_samples": args.warmup,
        "config": {
            "prompt_version": args.prompt_version,
            "policy": policy,
            "unanswerable_heuristic": True,
            "qa_profile": "latency",
            "siglip_phrase_bank": str(args.siglip_phrase_bank.expanduser().resolve())
            if args.siglip_phrase_bank
            else None,
            "siglip_embeddings": str(args.siglip_embeddings.expanduser().resolve())
            if args.siglip_embeddings
            else None,
            **feature_flags,
        },
        "model": "Qwen2-VL-2B-Instruct (Hailo-10H NPU)",
        "temperatures_start": start_temps,
        "hardware_environment": hardware_env,
        "resumed_from": str(args.resume) if args.resume else None,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Init direct QA backend
    backend = DirectQABackend(
        config=DirectQABackendConfig(
            simulate=False,
            hef_dir=hef_path.parent,
            vlm_hef_path=hef_path,
            qa_profile="latency",
            qa_policy=policy,
            enable_yolo=feature_flags["enable_yolo"],
            enable_ocr=feature_flags["enable_ocr"],
            media_frame_step=1,
            loop_video=False,
            prompt_version=args.prompt_version,
            siglip_phrase_bank_path=args.siglip_phrase_bank.expanduser().resolve()
            if args.siglip_phrase_bank
            else None,
            siglip_embeddings_path=args.siglip_embeddings.expanduser().resolve()
            if args.siglip_embeddings
            else None,
        )
    )

    t_start = time.perf_counter()
    try:
        # Warmup phase (excluded from scoring) — use first shard samples
        print(f"\n[bench] Warmup phase ({args.warmup} samples)...")
        warmup_done = 0
        for s in iter_samples(data_dir):
            if warmup_done >= args.warmup:
                break
            frame_rgb = cv2.cvtColor(s.image_bgr, cv2.COLOR_BGR2RGB)
            warm = backend.answer_visual_question(s.question, frame_rgb=frame_rgb)
            if not warm.attempts:
                raise RuntimeError(f"Warmup failed: {warm.answer}")
            warmup_done += 1
            print(f"  warmup {warmup_done}/{args.warmup}", flush=True)
        print("[bench] Warmup done.\n")

        # Main eval loop — stream samples one at a time
        results = list(completed_results)
        scored_count = len(results)
        acc_sum = sum(r["vizwiz_acc"] for r in results)

        print(f"[bench] Streaming evaluation over {n_total} samples...")
        seen = set()
        for sample in iter_samples(data_dir):
            if sample.question_id in seen:
                raise ValueError(f"Duplicate question ID: {sample.question_id}")
            seen.add(sample.question_id)
            if sample.question_id in completed_qids:
                continue

            frame_rgb = cv2.cvtColor(sample.image_bgr, cv2.COLOR_BGR2RGB)
            qa = backend.answer_visual_question(sample.question, frame_rgb=frame_rgb)

            if not qa.attempts:
                raise RuntimeError(f"No inference for {sample.question_id}: {qa.answer}")
            raw_prediction = str(qa.answer).strip()
            attempts = int(qa.attempts)
            score = response_score(raw_prediction)
            answerability_label = sample.answerability_label

            # Unanswerable heuristic
            pred = raw_prediction
            if should_mark_unanswerable(pred, score):
                pred = "unanswerable"

            # Official VizWiz accuracy
            abstained = pred == "unanswerable"
            sample_acc = vizwiz_accuracy_single(pred, sample.answers)
            correct_abstention = bool(abstained and answerability_label == "unanswerable")
            missed_abstention = bool((not abstained) and answerability_label == "unanswerable")
            false_abstention = bool(abstained and answerability_label == "answerable")
            yolo_objects = list(qa.yolo_objects or [])

            record = {
                "idx": sample.idx,
                "question_id": sample.question_id,
                "image_id": sample.image_id,
                "image_path": sample.image_path,
                "question": sample.question,
                "ground_truth_answers": sample.answers,
                "answerability_label": answerability_label,
                "category": sample.category,
                "majority_answer": sample.majority_answer,
                "model_output_text": raw_prediction,
                "scored_prediction": pred,
                "route": "direct",
                "attempts": attempts,
                "vlm_latency_ms": round(float(qa.vlm_latency_ms or qa.latency_ms), 3),
                "yolo_latency_ms": round(float(qa.yolo_latency_ms or 0.0), 3),
                "ocr_latency_ms": round(float(qa.ocr_latency_ms or 0.0), 3),
                "siglip_latency_ms": round(float(qa.siglip_latency_ms or 0.0), 3),
                "total_pipeline_latency_ms": round(
                    float(qa.total_pipeline_latency_ms or qa.latency_ms), 3
                ),
                "yolo_objects_detected": yolo_objects,
                "yolo_object_count": len(yolo_objects),
                "ocr_text_detected": qa.ocr_text or "",
                "siglip_cues_detected": list(qa.siglip_cues or []),
                "siglip_cue_count": len(qa.siglip_cues or []),
                "abstention_flag": abstained,
                "correct_abstention": correct_abstention,
                "missed_abstention": missed_abstention,
                "false_abstention": false_abstention,
                "vizwiz_acc": round(sample_acc, 4),
            }
            results.append(record)
            append_checkpoint(out_dir, record)

            scored_count += 1
            acc_sum += sample_acc
            running_acc = acc_sum / scored_count * 100.0
            elapsed = time.perf_counter() - t_start
            eta_s = (elapsed / scored_count) * (n_total - scored_count) if scored_count > 0 else 0

            if scored_count % 50 == 0 or scored_count == n_total or scored_count <= 5:
                print(
                    f"[bench] {scored_count}/{n_total} "
                    f"running_acc={running_acc:.2f}% "
                    f"vlm={record['vlm_latency_ms']:.0f}ms "
                    f"pipeline={record['total_pipeline_latency_ms']:.0f}ms "
                    f"elapsed={elapsed:.0f}s "
                    f"ETA={eta_s:.0f}s ({eta_s / 60:.1f}min)",
                    flush=True,
                )

    except KeyboardInterrupt:
        print(f"\n[bench] Interrupted at {len(results)}/{n_total}. Partial results saved.")
        print(f"[bench] Resume with: --resume {out_dir}")
        return 130
    finally:
        try:
            backend.close()
        except Exception:
            pass

    total_time = time.perf_counter() - t_start
    end_temps = capture_temperatures()

    # Compute final stats
    if not results or len({r["question_id"] for r in results}) != n_total or len(results) != n_total:
        print("[bench] Incomplete or duplicate questions. Check shards before resuming.")
        return 1

    overall_acc = sum(r["vizwiz_acc"] for r in results) / len(results) * 100.0
    n_unanswerable_pred = sum(1 for r in results if r["scored_prediction"] == "unanswerable")
    n_unanswerable_gt = sum(1 for r in results if r["answerability_label"] == "unanswerable")
    vlm_latencies = [float(r["vlm_latency_ms"]) for r in results]
    total_latencies = [float(r["total_pipeline_latency_ms"]) for r in results]
    siglip_latencies = [float(r["siglip_latency_ms"]) for r in results]
    avg_vlm_lat = mean(vlm_latencies)
    p50_vlm_lat = percentile(vlm_latencies, 50)
    p95_vlm_lat = percentile(vlm_latencies, 95)
    avg_total_lat = mean(total_latencies)
    p50_total_lat = percentile(total_latencies, 50)
    p95_total_lat = percentile(total_latencies, 95)
    avg_siglip_lat = mean(siglip_latencies)
    p50_siglip_lat = percentile(siglip_latencies, 50)
    p95_siglip_lat = percentile(siglip_latencies, 95)

    # Answerable vs unanswerable breakdown
    answerable = [r for r in results if r["answerability_label"] == "answerable"]
    unanswerable = [r for r in results if r["answerability_label"] == "unanswerable"]
    ans_acc = sum(r["vizwiz_acc"] for r in answerable) / len(answerable) * 100.0 if answerable else 0.0
    unans_acc = (
        sum(r["vizwiz_acc"] for r in unanswerable) / len(unanswerable) * 100.0 if unanswerable else 0.0
    )
    abstention_count = sum(1 for r in results if r["abstention_flag"])
    correct_abstentions = sum(1 for r in results if r["correct_abstention"])
    missed_abstentions = sum(1 for r in results if r["missed_abstention"])
    false_abstentions = sum(1 for r in results if r["false_abstention"])
    abstention_precision = (correct_abstentions / abstention_count) if abstention_count else 0.0
    abstention_recall = (correct_abstentions / len(unanswerable)) if unanswerable else 0.0

    final = {
        "metric": METRIC,
        "vizwiz_official_accuracy_percent": round(overall_acc, 2),
        "total_samples_scored": len(results),
        "total_samples_in_val": n_total,
        "coverage_percent": round(len(results) / n_total * 100.0, 1),
        "predicted_unanswerable": n_unanswerable_pred,
        "gt_unanswerable": n_unanswerable_gt,
        "answerable_accuracy_percent": round(ans_acc, 2),
        "unanswerable_accuracy_percent": round(unans_acc, 2),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "mean_vlm_latency_ms": round(avg_vlm_lat, 1),
        "p50_vlm_latency_ms": round(p50_vlm_lat, 1),
        "p95_vlm_latency_ms": round(p95_vlm_lat, 1),
        "mean_siglip_latency_ms": round(avg_siglip_lat, 1) if policy == "D" else None,
        "p50_siglip_latency_ms": round(p50_siglip_lat, 1) if policy == "D" else None,
        "p95_siglip_latency_ms": round(p95_siglip_lat, 1) if policy == "D" else None,
        "mean_total_pipeline_latency_ms": round(avg_total_lat, 1) if policy in {"B", "C", "D"} else None,
        "p50_total_pipeline_latency_ms": round(p50_total_lat, 1) if policy in {"B", "C", "D"} else None,
        "p95_total_pipeline_latency_ms": round(p95_total_lat, 1) if policy in {"B", "C", "D"} else None,
        "abstention_count": abstention_count,
        "correct_abstentions": correct_abstentions,
        "missed_abstentions": missed_abstentions,
        "false_abstentions": false_abstentions,
        "abstention_precision": round(abstention_precision, 4),
        "abstention_recall": round(abstention_recall, 4),
        "temperatures_start": start_temps,
        "temperatures_end": end_temps,
        "total_wall_seconds": round(total_time, 1),
        "answering_mode": "direct_vlm",
        "config": metadata["config"],
        "model": metadata["model"],
        "created_utc": datetime.now(UTC).isoformat(),
    }

    # Save final outputs
    (out_dir / "results.json").write_text(
        json.dumps({"metadata": metadata, "summary": final, "results": results}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "summary_official_vizwiz.json").write_text(
        json.dumps(final, indent=2),
        encoding="utf-8",
    )

    # Write markdown report
    md = [
        "# Official VizWiz VQA Benchmark — Qwen2-VL-2B (Hailo-10H NPU)",
        "",
        f"**Date**: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Configuration",
        "- Model: Qwen2-VL-2B-Instruct on Hailo-10H NPU",
        f"- Prompt version: v{args.prompt_version}",
        f"- Prompt policy: {policy}",
        f"- YOLO enabled: {feature_flags['enable_yolo']}",
        f"- OCR enabled: {feature_flags['enable_ocr']}",
        f"- SigLIP2 enabled: {feature_flags['enable_siglip2']}",
        "- Unanswerable heuristic: enabled",
        "- QA profile: latency",
        f"- Warmup: {args.warmup} samples (excluded)",
        "",
        "## Results",
        "",
        "| Metric | Value |",
        "|--------|------:|",
        f"| **Official VizWiz Accuracy** | **{overall_acc:.2f}%** |",
        f"| Samples scored | {len(results)} / {n_total} |",
        f"| Answerable accuracy | {ans_acc:.2f}% ({len(answerable)} samples) |",
        f"| Unanswerable accuracy | {unans_acc:.2f}% ({len(unanswerable)} samples) |",
        f"| Abstention precision | {abstention_precision:.4f} |",
        f"| Abstention recall | {abstention_recall:.4f} |",
        f"| Predicted unanswerable | {n_unanswerable_pred} |",
        f"| GT unanswerable | {n_unanswerable_gt} |",
        f"| Mean VLM latency | {avg_vlm_lat:.0f} ms |",
        f"| P50 VLM latency | {p50_vlm_lat:.0f} ms |",
        f"| P95 VLM latency | {p95_vlm_lat:.0f} ms |",
        f"| Mean SigLIP latency | {avg_siglip_lat:.0f} ms |"
        if policy == "D"
        else "| Mean SigLIP latency | n/a |",
        f"| P50 SigLIP latency | {p50_siglip_lat:.0f} ms |"
        if policy == "D"
        else "| P50 SigLIP latency | n/a |",
        f"| P95 SigLIP latency | {p95_siglip_lat:.0f} ms |"
        if policy == "D"
        else "| P95 SigLIP latency | n/a |",
        f"| Mean total pipeline latency | {avg_total_lat:.0f} ms |"
        if policy in {"B", "C", "D"}
        else "| Mean total pipeline latency | n/a |",
        f"| P50 total pipeline latency | {p50_total_lat:.0f} ms |"
        if policy in {"B", "C", "D"}
        else "| P50 total pipeline latency | n/a |",
        f"| P95 total pipeline latency | {p95_total_lat:.0f} ms |"
        if policy in {"B", "C", "D"}
        else "| P95 total pipeline latency | n/a |",
        f"| Total wall time | {total_time:.0f}s ({total_time / 60:.1f} min) |",
        f"| CPU temp start/end | {start_temps['cpu_temp_c']} / {end_temps['cpu_temp_c']} C |",
        f"| NPU temp start/end | {start_temps['npu_temp_c']} / {end_temps['npu_temp_c']} |",
        "",
    ]
    md.extend(
        [
            "",
            "## Answering Mode",
            "- Direct VLM question answering only",
            "- No route classifier",
            "- Policy A = VLM-only",
            "- Policy B = VLM + optional YOLO context",
            "- Policy C = VLM + optional OCR text",
            "- Policy D = VLM + optional SigLIP2 retrieval cues",
            "",
        ]
    )
    md.append("## Scoring Method")
    md.append("- VizWiz accuracy averaged over ten leave-one-out votes")
    md.append("- Answer normalization: `processPunctuation` + `processDigitArticle` from vqaEval.py")
    md.append("- Compare the normalized prediction with each of ten original answers.")
    md.append("")

    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Print summary
    print(f"\n{'=' * 70}")
    print("  OFFICIAL VIZWIZ VQA BENCHMARK RESULTS")
    print(f"{'=' * 70}")
    print("  Model:       Qwen2-VL-2B-Instruct (Hailo-10H NPU)")
    print(f"  Samples:     {len(results)} / {n_total}")
    print(f"  Accuracy:    {overall_acc:.2f}%")
    print(f"  Answerable:  {ans_acc:.2f}% ({len(answerable)} samples)")
    print(f"  Unanswerable:{unans_acc:.2f}% ({len(unanswerable)} samples)")
    print(f"  VLM p50/p95: {p50_vlm_lat:.0f} / {p95_vlm_lat:.0f} ms")
    if policy == "D":
        print(f"  SigLIP p50/p95:{p50_siglip_lat:.0f} / {p95_siglip_lat:.0f} ms")
    if policy in {"B", "C", "D"}:
        print(f"  Pipe p50/p95:{p50_total_lat:.0f} / {p95_total_lat:.0f} ms")
    print(f"  Wall time:   {total_time:.0f}s ({total_time / 60:.1f} min)")
    print(f"  Output:      {out_dir}")
    print(f"{'=' * 70}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
