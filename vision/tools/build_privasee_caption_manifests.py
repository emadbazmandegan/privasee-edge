#!/usr/bin/env python3
"""
Build locked VizWiz-centered manifests for Privasee caption research.

The output protocol is intentionally tiered:

- dev_full: full local development pool derived from official VizWiz-Captions train
- dev_confirm: larger stratified subset for shortlist confirmation
- dev_fast: smaller stratified subset for fast iteration
- dev_safety_subset: manual-safety subset nested inside dev_fast
- locked_test: full local locked-test pool derived from official VizWiz-Captions val
- locked_test_safety_subset: manual-safety subset nested inside locked_test
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

VISION_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PARQUET = VISION_ROOT / "data" / "raw" / "external" / "vizwiz_train" / "data"
DEFAULT_VAL_PARQUET = VISION_ROOT / "data" / "raw" / "external" / "vizwiz_vqa"
DEFAULT_TRAIN_IMAGES = VISION_ROOT / "data" / "raw" / "external" / "vizwiz_caption_images" / "train"
DEFAULT_VAL_IMAGES = VISION_ROOT / "data" / "raw" / "external" / "vizwiz_caption_images" / "val"
DEFAULT_TRAIN_ANN = (
    VISION_ROOT / "data" / "raw" / "external" / "vizwiz_caption" / "annotations" / "train.json"
)
DEFAULT_VAL_ANN = (
    VISION_ROOT / "data" / "raw" / "external" / "vizwiz_caption" / "annotations" / "val.json"
)
DEFAULT_OUT_DIR = VISION_ROOT / "data" / "manifests" / "tasks"


@dataclass(frozen=True)
class AnnotationMeta:
    image_id: int
    text_detected: bool | None
    captions_count: int


@dataclass(frozen=True)
class ManifestRow:
    sample_id: str
    split: str
    source_split: str
    filename: str
    question_id: str
    image_id: int | None
    question: str
    text_detected: bool | None
    text_present_bucket: str
    answerability_bucket: str
    answerability_source: str
    quality_bucket: str
    captions_count: int
    source_parquet: str


def resolve_parquet_files(parquet_input: Path) -> list[Path]:
    path = parquet_input.expanduser().resolve()
    if path.is_file():
        return [path]
    files = sorted(path.glob("*.parquet"))
    if files:
        return files
    raise FileNotFoundError(f"No parquet files found at: {path}")


def resolve_image_dir(image_input: Path) -> Path:
    path = image_input.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Image directory not found: {path}")
    if next(path.glob("*.jpg"), None) is None:
        raise FileNotFoundError(f"No jpg images found in directory: {path}")
    return path


def load_annotation_index(annotations_path: Path) -> dict[str, AnnotationMeta]:
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    image_meta: dict[str, dict[str, Any]] = {}
    for image in data["images"]:
        image_meta[str(image["file_name"])] = {
            "image_id": int(image["id"]),
            "text_detected": image.get("text_detected"),
        }

    caption_counts: Counter[str] = Counter()
    image_id_to_filename = {int(image["id"]): str(image["file_name"]) for image in data["images"]}
    for ann in data["annotations"]:
        caption = str(ann.get("caption", "")).strip()
        if not caption:
            continue
        filename = image_id_to_filename.get(int(ann["image_id"]))
        if filename:
            caption_counts[filename] += 1

    out: dict[str, AnnotationMeta] = {}
    for filename, meta in image_meta.items():
        out[filename] = AnnotationMeta(
            image_id=int(meta["image_id"]),
            text_detected=meta["text_detected"],
            captions_count=int(caption_counts.get(filename, 0)),
        )
    return out


def normalize_filename(row: dict[str, Any]) -> tuple[str, str]:
    if "filename" in row:
        filename = str(row["filename"]).strip()
        return filename, filename.removesuffix(".jpg")
    question_id = str(row.get("question_id", "")).strip()
    if not question_id:
        raise ValueError("Row is missing both filename and question_id.")
    filename = question_id if question_id.lower().endswith(".jpg") else f"{question_id}.jpg"
    return filename, question_id


def classify_answerability(
    answers: list[str] | None,
    *,
    answerable_flag: Any = None,
    category: str | None = None,
) -> tuple[str, str]:
    if answerable_flag is not None and str(answerable_flag).strip() not in {"", "1", "True", "true"}:
        return "unanswerable", "answerable_flag"

    if str(category or "").strip().lower() == "unanswerable":
        return "unanswerable", "category"

    normalized_answers = [
        str(answer or "").strip().lower() for answer in (answers or []) if str(answer or "").strip()
    ]
    if not normalized_answers:
        return "unknown", "missing_answers"

    unanswerable_count = sum(answer == "unanswerable" for answer in normalized_answers)
    if unanswerable_count == 0:
        return "answerable", "answers"

    ratio = unanswerable_count / float(len(normalized_answers))
    if ratio >= 0.6:
        return "unanswerable", "answers"
    return "borderline", "answers"


def load_manifest_rows(
    parquet_input: Path,
    annotations_path: Path,
    *,
    split_name: str,
    source_split: str,
) -> list[ManifestRow]:
    import pyarrow.parquet as pq

    annotation_index = load_annotation_index(annotations_path)
    rows: list[ManifestRow] = []
    seen: set[str] = set()
    for parquet_file in resolve_parquet_files(parquet_input):
        available_columns = set(pq.ParquetFile(parquet_file).schema_arrow.names)
        columns = [
            column
            for column in (
                "filename",
                "question_id",
                "question",
                "answers",
                "answerable",
                "category",
                "id",
            )
            if column in available_columns
        ]
        if "filename" not in columns and "question_id" not in columns:
            continue

        table = pq.read_table(parquet_file, columns=columns)
        for row in table.to_pylist():
            filename, question_id = normalize_filename(row)
            if filename in seen:
                continue
            annotation_meta = annotation_index.get(filename)
            if annotation_meta is None or annotation_meta.captions_count <= 0:
                continue
            answerability_bucket, answerability_source = classify_answerability(
                row.get("answers"),
                answerable_flag=row.get("answerable"),
                category=row.get("category"),
            )
            text_detected = annotation_meta.text_detected
            text_present_bucket = (
                "text_present"
                if text_detected is True
                else "no_text"
                if text_detected is False
                else "unknown"
            )
            rows.append(
                ManifestRow(
                    sample_id=f"{split_name}:{filename}",
                    split=split_name,
                    source_split=source_split,
                    filename=filename,
                    question_id=question_id,
                    image_id=annotation_meta.image_id,
                    question=str(row.get("question", "")).strip(),
                    text_detected=text_detected,
                    text_present_bucket=text_present_bucket,
                    answerability_bucket=answerability_bucket,
                    answerability_source=answerability_source,
                    quality_bucket="unknown",
                    captions_count=annotation_meta.captions_count,
                    source_parquet=parquet_file.name,
                )
            )
            seen.add(filename)
    rows.sort(key=lambda item: item.filename)
    return rows


def load_manifest_rows_from_image_dir(
    image_dir: Path,
    annotations_path: Path,
    *,
    split_name: str,
    source_split: str,
) -> list[ManifestRow]:
    annotation_index = load_annotation_index(annotations_path)
    resolved_image_dir = resolve_image_dir(image_dir)
    rows: list[ManifestRow] = []
    for filename in sorted(annotation_index):
        annotation_meta = annotation_index[filename]
        if annotation_meta.captions_count <= 0:
            continue
        if not (resolved_image_dir / filename).exists():
            continue
        text_detected = annotation_meta.text_detected
        rows.append(
            ManifestRow(
                sample_id=f"{split_name}:{filename}",
                split=split_name,
                source_split=source_split,
                filename=filename,
                question_id=filename.removesuffix(".jpg"),
                image_id=annotation_meta.image_id,
                question="",
                text_detected=text_detected,
                text_present_bucket="text_present"
                if text_detected is True
                else "no_text"
                if text_detected is False
                else "unknown",
                answerability_bucket="unknown",
                answerability_source="caption_annotations",
                quality_bucket="unknown",
                captions_count=annotation_meta.captions_count,
                source_parquet="",
            )
        )
    rows.sort(key=lambda item: item.filename)
    return rows


def _group_key(row: ManifestRow) -> tuple[str, str]:
    return (row.text_present_bucket, row.answerability_bucket)


def stratified_sample(rows: list[ManifestRow], sample_size: int, seed: int) -> list[ManifestRow]:
    if sample_size <= 0 or sample_size >= len(rows):
        return list(rows)

    grouped: dict[tuple[str, str], list[ManifestRow]] = defaultdict(list)
    for row in rows:
        grouped[_group_key(row)].append(row)

    ordered_groups = sorted(grouped.items(), key=lambda item: item[0])
    rng = random.Random(seed)
    shuffled_groups: dict[tuple[str, str], list[ManifestRow]] = {}
    for key, values in ordered_groups:
        copied = list(values)
        rng.shuffle(copied)
        shuffled_groups[key] = copied

    targets: dict[tuple[str, str], int] = {}
    exact_allocations: dict[tuple[str, str], float] = {}
    total_count = len(rows)
    for key, values in ordered_groups:
        exact = sample_size * (len(values) / float(total_count))
        exact_allocations[key] = exact
        targets[key] = min(len(values), int(exact))

    if sample_size >= len(ordered_groups):
        for key, values in ordered_groups:
            if values and targets[key] == 0:
                targets[key] = 1

    while sum(targets.values()) > sample_size:
        reduction_order = sorted(
            ordered_groups,
            key=lambda item: (
                targets[item[0]],
                len(item[1]),
                exact_allocations[item[0]] - targets[item[0]],
            ),
            reverse=True,
        )
        for key, _ in reduction_order:
            if targets[key] > 1 or (sample_size < len(ordered_groups) and targets[key] > 0):
                targets[key] -= 1
                break

    while sum(targets.values()) < sample_size:
        expansion_order = sorted(
            ordered_groups,
            key=lambda item: (exact_allocations[item[0]] - targets[item[0]], len(item[1])),
            reverse=True,
        )
        expanded = False
        for key, values in expansion_order:
            if targets[key] < len(values):
                targets[key] += 1
                expanded = True
                break
        if not expanded:
            break

    sampled: list[ManifestRow] = []
    for key, _ in ordered_groups:
        sampled.extend(shuffled_groups[key][: targets[key]])
    sampled.sort(key=lambda item: item.filename)
    return sampled


def summarize(rows: list[ManifestRow]) -> dict[str, Any]:
    return {
        "count": len(rows),
        "text_present_bucket": dict(Counter(row.text_present_bucket for row in rows)),
        "answerability_bucket": dict(Counter(row.answerability_bucket for row in rows)),
        "cross_counts": dict(
            Counter(f"{row.text_present_bucket}|{row.answerability_bucket}" for row in rows)
        ),
    }


def summarize_with_manifest(rows: list[ManifestRow], manifest_name: str) -> dict[str, Any]:
    summary = summarize(rows)
    summary["manifest"] = manifest_name
    return summary


def write_jsonl(path: Path, rows: list[ManifestRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(row), ensure_ascii=True) for row in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _cap_size(rows: list[ManifestRow], requested_size: int) -> int:
    if requested_size <= 0:
        return len(rows)
    return min(len(rows), requested_size)


def choose_nested_subsets(
    dev_rows: list[ManifestRow],
    *,
    confirm_size: int,
    fast_size: int,
    safety_size: int,
    seed: int,
) -> tuple[list[ManifestRow], list[ManifestRow], list[ManifestRow]]:
    confirm_rows = stratified_sample(dev_rows, _cap_size(dev_rows, confirm_size), seed)
    fast_rows = stratified_sample(confirm_rows, _cap_size(confirm_rows, fast_size), seed + 1)
    safety_rows = stratified_sample(fast_rows, _cap_size(fast_rows, safety_size), seed + 2)
    return confirm_rows, fast_rows, safety_rows


def relabel_rows(rows: list[ManifestRow], split_name: str) -> list[ManifestRow]:
    relabeled = [
        replace(row, split=split_name, sample_id=f"{split_name}:{row.filename}") for row in rows
    ]
    relabeled.sort(key=lambda item: item.filename)
    return relabeled


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Privasee caption research manifests")
    parser.add_argument("--train-parquet", type=Path, default=DEFAULT_TRAIN_PARQUET)
    parser.add_argument("--val-parquet", type=Path, default=DEFAULT_VAL_PARQUET)
    parser.add_argument("--train-images", type=Path, default=DEFAULT_TRAIN_IMAGES)
    parser.add_argument("--val-images", type=Path, default=DEFAULT_VAL_IMAGES)
    parser.add_argument("--train-annotations", type=Path, default=DEFAULT_TRAIN_ANN)
    parser.add_argument("--val-annotations", type=Path, default=DEFAULT_VAL_ANN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dev-confirm-size", type=int, default=3000)
    parser.add_argument("--dev-fast-size", type=int, default=1000)
    parser.add_argument("--dev-safety-size", type=int, default=500)
    parser.add_argument("--test-safety-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.train_images is not None and args.train_images.exists():
        dev_full_rows = load_manifest_rows_from_image_dir(
            args.train_images,
            args.train_annotations,
            split_name="dev_full",
            source_split="train",
        )
    else:
        dev_full_rows = load_manifest_rows(
            args.train_parquet,
            args.train_annotations,
            split_name="dev_full",
            source_split="train",
        )

    if args.val_images is not None and args.val_images.exists():
        locked_test_rows = load_manifest_rows_from_image_dir(
            args.val_images,
            args.val_annotations,
            split_name="locked_test",
            source_split="val",
        )
    else:
        locked_test_rows = load_manifest_rows(
            args.val_parquet,
            args.val_annotations,
            split_name="locked_test",
            source_split="val",
        )

    dev_confirm_rows, dev_fast_rows, dev_safety_rows = choose_nested_subsets(
        dev_full_rows,
        confirm_size=int(args.dev_confirm_size),
        fast_size=int(args.dev_fast_size),
        safety_size=int(args.dev_safety_size),
        seed=int(args.seed),
    )
    dev_confirm_rows = relabel_rows(dev_confirm_rows, "dev_confirm")
    dev_fast_rows = relabel_rows(dev_fast_rows, "dev_fast")
    dev_safety_rows = relabel_rows(dev_safety_rows, "dev_safety")
    locked_test_safety_rows = stratified_sample(
        locked_test_rows,
        _cap_size(locked_test_rows, int(args.test_safety_size)),
        int(args.seed) + 10,
    )
    locked_test_safety_rows = relabel_rows(locked_test_safety_rows, "locked_test_safety")

    out_dir = args.out_dir.expanduser().resolve()
    write_jsonl(out_dir / "privasee_caption_dev_full.jsonl", dev_full_rows)
    write_jsonl(out_dir / "privasee_caption_dev_confirm.jsonl", dev_confirm_rows)
    write_jsonl(out_dir / "privasee_caption_dev_fast.jsonl", dev_fast_rows)
    write_jsonl(out_dir / "privasee_caption_dev_safety_subset.jsonl", dev_safety_rows)
    write_jsonl(out_dir / "privasee_caption_locked_test.jsonl", locked_test_rows)
    write_jsonl(out_dir / "privasee_caption_locked_test_safety_subset.jsonl", locked_test_safety_rows)

    # Backward-compatible aliases while the rest of the tooling is migrating.
    write_jsonl(out_dir / "privasee_caption_dev.jsonl", dev_full_rows)

    summary = {
        "seed": int(args.seed),
        "requested_sizes": {
            "dev_confirm": int(args.dev_confirm_size),
            "dev_fast": int(args.dev_fast_size),
            "dev_safety_subset": int(args.dev_safety_size),
            "locked_test_safety_subset": int(args.test_safety_size),
        },
        "manifests": {
            "dev_full": summarize_with_manifest(dev_full_rows, "privasee_caption_dev_full.jsonl"),
            "dev_confirm": summarize_with_manifest(
                dev_confirm_rows, "privasee_caption_dev_confirm.jsonl"
            ),
            "dev_fast": summarize_with_manifest(dev_fast_rows, "privasee_caption_dev_fast.jsonl"),
            "dev_safety_subset": summarize_with_manifest(
                dev_safety_rows, "privasee_caption_dev_safety_subset.jsonl"
            ),
            "locked_test": summarize_with_manifest(
                locked_test_rows, "privasee_caption_locked_test.jsonl"
            ),
            "locked_test_safety_subset": summarize_with_manifest(
                locked_test_safety_rows,
                "privasee_caption_locked_test_safety_subset.jsonl",
            ),
        },
        "nesting": {
            "dev_fast_within_dev_confirm": True,
            "dev_safety_subset_within_dev_fast": True,
            "locked_test_safety_subset_within_locked_test": True,
        },
        "local_data_notice": {
            "dev_full_rows_available": len(dev_full_rows),
            "locked_test_rows_available": len(locked_test_rows),
            "note": (
                "Counts reflect the local dataset currently present on disk. "
                "They may be smaller than the official VizWiz-Captions split sizes if shards are missing."
            ),
        },
    }
    (out_dir / "privasee_caption_manifest_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
