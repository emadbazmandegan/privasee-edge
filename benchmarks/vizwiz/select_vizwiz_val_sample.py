#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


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

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from benchmarks.vizwiz import vizwiz_official_bench as bench
from benchmarks.vizwiz.pipeline.hailo_models import OCRPipeline, SharedHailoDevice

SEED = 20260309
SAMPLE_SIZE = 1000
MIN_TEXT_BOX_AREA_RATIO = 0.001
MAX_TEXT_BOX_AREA_RATIO = 0.30
MIN_TEXT_BOX_ASPECT = 0.20
MAX_TEXT_BOX_ASPECT = 20.0


@dataclass(frozen=True)
class SampleMeta:
    question_id: str
    question: str
    category: str
    source_shard: str
    source_row_index: int
    answerability: str
    majority_answer: str
    text_present_proxy: bool
    question_text_flag: bool
    ocr_region_count: int
    ocr_region_count_filtered: int
    ocr_area_ratio_filtered: float
    blur_score: float
    blur_bucket: str = ""

    @property
    def stratum(self) -> tuple[str, str, str]:
        return (
            self.answerability,
            "text" if self.text_present_proxy else "no_text",
            self.blur_bucket,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a stratified, reproducible VizWiz QA val sample."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / Path("vision/data/raw/external/vizwiz_vqa"),
        help="Directory containing official VizWiz QA val-*.parquet shards.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "sample1000",
        help="Output directory for the sampled parquet and manifests.",
    )
    parser.add_argument(
        "--hef-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / Path("vision/models/hef"),
        help="Directory containing ocr_det.hef and ocr.hef.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    return parser.parse_args()


def majority_vote(answers: list[str]) -> str:
    votes = [str(answer).strip() for answer in answers if str(answer).strip()]
    if not votes:
        return ""
    return Counter(votes).most_common(1)[0][0]


def decode_image(image_obj: dict[str, Any]) -> np.ndarray | None:
    raw = image_obj.get("bytes") if isinstance(image_obj, dict) else None
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def blur_score(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def filtered_text_regions(ocr: OCRPipeline, frame_rgb: np.ndarray) -> tuple[int, int, float]:
    fh, fw = frame_rgb.shape[:2]
    frame_area = max(float(fh * fw), 1.0)
    det_input = cv2.resize(frame_rgb, (ocr._det._input_w, ocr._det._input_h))
    det_input = np.expand_dims(det_input.astype(np.uint8), axis=0)
    outputs = ocr._det._run_inference(det_input)
    all_regions = ocr._parse_text_regions(outputs, frame_rgb.shape[:2])

    filtered = []
    for x1, y1, x2, y2 in all_regions:
        width = max(x2 - x1, 1)
        height = max(y2 - y1, 1)
        area_ratio = (width * height) / frame_area
        aspect = width / max(height, 1)
        if area_ratio < MIN_TEXT_BOX_AREA_RATIO or area_ratio > MAX_TEXT_BOX_AREA_RATIO:
            continue
        if aspect < MIN_TEXT_BOX_ASPECT or aspect > MAX_TEXT_BOX_ASPECT:
            continue
        filtered.append((x1, y1, x2, y2))

    filtered_area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in filtered)
    filtered_area_ratio = float(filtered_area) / frame_area
    return len(all_regions), len(filtered), filtered_area_ratio


def kmeans_threshold(values: list[float]) -> float:
    arr = np.log1p(np.asarray(values, dtype=np.float64))
    if arr.size == 0:
        raise ValueError("Cannot compute threshold from an empty value list.")
    c0 = float(np.quantile(arr, 0.25))
    c1 = float(np.quantile(arr, 0.75))
    if math.isclose(c0, c1):
        return float(np.expm1(c0))
    for _ in range(64):
        dist0 = np.abs(arr - c0)
        dist1 = np.abs(arr - c1)
        labels = dist0 <= dist1
        new_c0 = float(arr[labels].mean()) if np.any(labels) else c0
        new_c1 = float(arr[~labels].mean()) if np.any(~labels) else c1
        if math.isclose(new_c0, c0, rel_tol=1e-9, abs_tol=1e-9) and math.isclose(
            new_c1, c1, rel_tol=1e-9, abs_tol=1e-9
        ):
            break
        c0, c1 = new_c0, new_c1
    lo, hi = sorted((c0, c1))
    return float(np.expm1((lo + hi) / 2.0))


def deterministic_key(seed: int, question_id: str) -> str:
    return hashlib.sha256(f"{seed}:{question_id}".encode("utf-8")).hexdigest()


def allocate_quotas(
    stratum_counts: dict[tuple[str, str, str], int], sample_size: int
) -> dict[tuple[str, str, str], int]:
    active = {key: count for key, count in stratum_counts.items() if count > 0}
    total = sum(active.values())
    if sample_size > total:
        raise ValueError(f"Requested sample_size={sample_size} but dataset only has {total} rows.")

    quotas = {key: 0 for key in active}
    if len(active) <= sample_size:
        for key in active:
            quotas[key] = 1
        remaining = sample_size - len(active)
        effective_counts = {key: count - 1 for key, count in active.items()}
    else:
        remaining = sample_size
        effective_counts = active.copy()

    effective_total = sum(effective_counts.values())
    if remaining <= 0 or effective_total <= 0:
        return quotas

    raw_targets = {}
    assigned = 0
    remainders = []
    for key in sorted(active):
        target = remaining * (effective_counts[key] / effective_total)
        floor_target = min(effective_counts[key], int(math.floor(target)))
        quotas[key] += floor_target
        assigned += floor_target
        remainders.append((target - floor_target, key))
        raw_targets[key] = target

    leftover = remaining - assigned
    for _, key in sorted(remainders, key=lambda item: (-item[0], item[1])):
        if leftover <= 0:
            break
        if quotas[key] < active[key]:
            quotas[key] += 1
            leftover -= 1

    if leftover != 0:
        raise RuntimeError(f"Failed to allocate all sample slots. leftover={leftover}")

    return quotas


def collect_metadata(data_dir: Path, hef_dir: Path) -> tuple[list[SampleMeta], float]:
    det_hef = hef_dir / "ocr_det.hef"
    rec_hef = hef_dir / "ocr.hef"
    if not det_hef.exists() or not rec_hef.exists():
        raise FileNotFoundError(f"Missing OCR HEFs in {hef_dir}")

    metas: list[SampleMeta] = []
    blur_scores: list[float] = []

    device = SharedHailoDevice()
    ocr = OCRPipeline(device, det_hef, rec_hef)
    try:
        shard_paths = sorted(data_dir.glob("val-*.parquet"))
        if not shard_paths:
            raise FileNotFoundError(f"No val-*.parquet shards found in {data_dir}")

        for shard_path in shard_paths:
            table = pq.read_table(
                shard_path, columns=["question_id", "question", "answers", "category", "image"]
            )
            rows = table.to_pylist()
            for row_index, row in enumerate(rows):
                frame_bgr = decode_image(row["image"])
                if frame_bgr is None:
                    continue
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                question_text_flag = bench.question_has_text_cues(row["question"])
                region_count, region_count_filtered, filtered_area_ratio = filtered_text_regions(
                    ocr, frame_rgb
                )
                text_present_proxy = question_text_flag or region_count_filtered > 0
                score = blur_score(frame_bgr)
                blur_scores.append(score)
                metas.append(
                    SampleMeta(
                        question_id=row["question_id"],
                        question=row["question"],
                        category=row["category"],
                        source_shard=shard_path.name,
                        source_row_index=row_index,
                        answerability="unanswerable"
                        if str(row["category"]).strip().lower() == "unanswerable"
                        else "answerable",
                        majority_answer=majority_vote(row["answers"]),
                        text_present_proxy=text_present_proxy,
                        question_text_flag=question_text_flag,
                        ocr_region_count=region_count,
                        ocr_region_count_filtered=region_count_filtered,
                        ocr_area_ratio_filtered=filtered_area_ratio,
                        blur_score=score,
                    )
                )
    finally:
        ocr.close()

    threshold = kmeans_threshold(blur_scores)
    with_buckets = [
        SampleMeta(
            **{**asdict(meta), "blur_bucket": "blurry" if meta.blur_score <= threshold else "clear"}
        )
        for meta in metas
    ]
    return with_buckets, threshold


def select_records(
    metas: list[SampleMeta], sample_size: int, seed: int
) -> tuple[list[SampleMeta], dict[tuple[str, str, str], int]]:
    by_stratum: dict[tuple[str, str, str], list[SampleMeta]] = defaultdict(list)
    for meta in metas:
        by_stratum[meta.stratum].append(meta)

    stratum_counts = {key: len(items) for key, items in by_stratum.items()}
    quotas = allocate_quotas(stratum_counts, sample_size)

    selected: list[SampleMeta] = []
    for key in sorted(by_stratum):
        items = sorted(
            by_stratum[key],
            key=lambda meta: (deterministic_key(seed, meta.question_id), meta.question_id),
        )
        selected.extend(items[: quotas.get(key, 0)])

    selected.sort(key=lambda meta: meta.question_id)
    if len(selected) != sample_size:
        raise RuntimeError(f"Expected {sample_size} selected samples but got {len(selected)}.")
    return selected, quotas


def build_selected_table(data_dir: Path, selected: list[SampleMeta]) -> pa.Table:
    selected_by_shard: dict[str, dict[int, SampleMeta]] = defaultdict(dict)
    for meta in selected:
        selected_by_shard[meta.source_shard][meta.source_row_index] = meta

    selected_rows: list[dict[str, Any]] = []
    selected_order = {meta.question_id: idx for idx, meta in enumerate(selected)}
    for shard_name in sorted(selected_by_shard):
        shard_path = data_dir / shard_name
        table = pq.read_table(shard_path)
        rows = table.to_pylist()
        for row_index in sorted(selected_by_shard[shard_name]):
            row = rows[row_index]
            meta = selected_by_shard[shard_name][row_index]
            row["selection_meta"] = {
                "answerability": meta.answerability,
                "question_text_flag": meta.question_text_flag,
                "text_present_proxy": meta.text_present_proxy,
                "ocr_region_count": meta.ocr_region_count,
                "ocr_region_count_filtered": meta.ocr_region_count_filtered,
                "ocr_area_ratio_filtered": meta.ocr_area_ratio_filtered,
                "blur_score": meta.blur_score,
                "blur_bucket": meta.blur_bucket,
                "source_shard": meta.source_shard,
                "source_row_index": meta.source_row_index,
            }
            selected_rows.append(row)

    selected_rows.sort(key=lambda row: selected_order[row["question_id"]])
    return pa.Table.from_pylist(selected_rows)


def write_manifest_csv(path: Path, selected: list[SampleMeta]) -> None:
    fieldnames = [
        "question_id",
        "question",
        "category",
        "answerability",
        "majority_answer",
        "question_text_flag",
        "text_present_proxy",
        "ocr_region_count",
        "ocr_region_count_filtered",
        "ocr_area_ratio_filtered",
        "blur_score",
        "blur_bucket",
        "source_shard",
        "source_row_index",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for meta in selected:
            writer.writerow(
                {
                    "question_id": meta.question_id,
                    "question": meta.question,
                    "category": meta.category,
                    "answerability": meta.answerability,
                    "majority_answer": meta.majority_answer,
                    "question_text_flag": int(meta.question_text_flag),
                    "text_present_proxy": int(meta.text_present_proxy),
                    "ocr_region_count": meta.ocr_region_count,
                    "ocr_region_count_filtered": meta.ocr_region_count_filtered,
                    "ocr_area_ratio_filtered": f"{meta.ocr_area_ratio_filtered:.6f}",
                    "blur_score": f"{meta.blur_score:.6f}",
                    "blur_bucket": meta.blur_bucket,
                    "source_shard": meta.source_shard,
                    "source_row_index": meta.source_row_index,
                }
            )


def summarize_distribution(metas: list[SampleMeta]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "count": len(metas),
        "answerability": Counter(meta.answerability for meta in metas),
        "text_present_proxy": Counter(
            "text" if meta.text_present_proxy else "no_text" for meta in metas
        ),
        "blur_bucket": Counter(meta.blur_bucket for meta in metas),
        "strata": Counter("|".join(meta.stratum) for meta in metas),
    }
    return {
        key: dict(sorted(value.items())) for key, value in summary.items() if isinstance(value, Counter)
    } | {"count": len(metas)}


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metas, blur_threshold = collect_metadata(data_dir, args.hef_dir.expanduser().resolve())
    selected, quotas = select_records(metas, args.sample_size, args.seed)
    selected_table = build_selected_table(data_dir, selected)

    parquet_path = output_dir / "val-00000-of-00001.parquet"
    pq.write_table(selected_table, parquet_path)
    write_manifest_csv(output_dir / "sample_manifest.csv", selected)

    summary = {
        "source_data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "sample_size": args.sample_size,
        "seed": args.seed,
        "selection_method": "stratified proportional allocation with deterministic seeded ordering within each stratum",
        "stratification_dimensions": [
            "answerability (official category: unanswerable vs everything else)",
            "text_present_proxy (question text cues OR OCR-detector text regions after geometric filtering)",
            "blur_bucket (dataset-wide sharpness split from 1D k-means on log Laplacian variance)",
        ],
        "blur_threshold_laplacian_var": blur_threshold,
        "text_box_filters": {
            "min_area_ratio": MIN_TEXT_BOX_AREA_RATIO,
            "max_area_ratio": MAX_TEXT_BOX_AREA_RATIO,
            "min_aspect": MIN_TEXT_BOX_ASPECT,
            "max_aspect": MAX_TEXT_BOX_ASPECT,
        },
        "full_dataset_distribution": summarize_distribution(metas),
        "sample_distribution": summarize_distribution(selected),
        "stratum_quotas": {"|".join(key): value for key, value in sorted(quotas.items())},
    }
    with (output_dir / "sample_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
