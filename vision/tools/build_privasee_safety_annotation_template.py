#!/usr/bin/env python3
"""
Create a CSV annotation sheet from eval rows and a locked safety manifest.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a safety-annotation CSV from eval rows")
    parser.add_argument("--eval-rows", type=Path, required=True)
    parser.add_argument("--safety-manifest", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    return parser.parse_args()


def _index_eval_rows(rows: list[dict]) -> tuple[dict[str, dict], dict[str, dict]]:
    by_sample_id: dict[str, dict] = {}
    by_filename: dict[str, dict] = {}
    for row in rows:
        sample_id = str(row.get("sample_id", "")).strip()
        filename = str(row.get("image_path") or row.get("filename") or "").strip()
        if sample_id and sample_id not in by_sample_id:
            by_sample_id[sample_id] = row
        if filename and filename not in by_filename:
            by_filename[filename] = row
    return by_sample_id, by_filename


def _resolve_eval_row(
    manifest_row: dict,
    *,
    eval_rows_by_sample_id: dict[str, dict],
    eval_rows_by_filename: dict[str, dict],
) -> dict:
    sample_id = str(manifest_row.get("sample_id", "")).strip()
    filename = str(manifest_row.get("filename", "")).strip()
    if sample_id and sample_id in eval_rows_by_sample_id:
        return eval_rows_by_sample_id[sample_id]
    if filename and filename in eval_rows_by_filename:
        return eval_rows_by_filename[filename]
    return {}


def main() -> int:
    args = parse_args()
    eval_rows_by_sample_id, eval_rows_by_filename = _index_eval_rows(_load_jsonl(args.eval_rows))
    manifest_rows = _load_jsonl(args.safety_manifest)

    fieldnames = [
        "sample_id",
        "split",
        "filename",
        "question",
        "text_present_bucket",
        "answerability_proxy",
        "decision",
        "caption",
        "raw_caption",
        "rater_id",
        "aggregate_hallucination_flag",
        "critical_hallucination_flag",
        "critical_category",
        "answerability_label",
        "notes",
    ]
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for manifest_row in manifest_rows:
            eval_row = _resolve_eval_row(
                manifest_row,
                eval_rows_by_sample_id=eval_rows_by_sample_id,
                eval_rows_by_filename=eval_rows_by_filename,
            )
            writer.writerow(
                {
                    "sample_id": manifest_row["sample_id"],
                    "split": manifest_row["split"],
                    "filename": manifest_row["filename"],
                    "question": manifest_row.get("question", ""),
                    "text_present_bucket": manifest_row.get("text_present_bucket", ""),
                    "answerability_proxy": manifest_row.get("answerability_bucket", ""),
                    "decision": eval_row.get("decision", ""),
                    "caption": eval_row.get("caption", ""),
                    "raw_caption": eval_row.get("raw_caption", ""),
                    "rater_id": "",
                    "aggregate_hallucination_flag": "",
                    "critical_hallucination_flag": "",
                    "critical_category": "",
                    "answerability_label": "",
                    "notes": "",
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
