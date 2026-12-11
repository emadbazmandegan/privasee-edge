#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .scoring import METRIC
else:
    from scoring import METRIC


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate repeated VizWiz QA policy runs.")
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path(__file__).resolve().parent / "runs",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output-prefix", type=str, default="repeat_aggregate")
    parser.add_argument(
        "--policies",
        nargs="+",
        default=["A", "B", "C", "D"],
        help="Policies to aggregate.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def stdev(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def normalize_policy(name: str) -> str:
    return name.strip().upper()


def normalize_output(text: str) -> str:
    return str(text or "").strip()


def aggregate_policy(policy: str, run_dirs: list[Path]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    combined_rows: list[dict[str, Any]] = []
    by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
    run_summaries: list[dict[str, Any]] = []

    for run_dir in sorted(run_dirs):
        run_name = run_dir.name
        run_number = int(run_name.split("run")[-1])
        results_path = run_dir / "results_partial.jsonl"
        summary_path = run_dir / "summary_official_vizwiz.json"
        metadata_path = run_dir / "metadata.json"

        summary = load_json(summary_path)
        metadata = load_json(metadata_path)
        if summary.get("metric") != METRIC or metadata["config"]["policy"] != policy:
            raise ValueError(f"Unexpected metric or policy in {run_dir}")
        run_summaries.append({"run_number": run_number, "summary": summary, "metadata": metadata})

        with results_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                combined = {
                    "policy": policy,
                    "run_number": run_number,
                    **row,
                }
                combined_rows.append(combined)
                by_query[row["question_id"]].append(combined)

    if not by_query or any(
        sorted(row["run_number"] for row in rows) != list(range(1, len(run_dirs) + 1))
        for rows in by_query.values()
    ):
        raise ValueError(f"Missing or duplicate repeats for {policy}")
    combined_rows.sort(key=lambda row: (row["policy"], row["run_number"], row["idx"]))

    averaged_vlm_latencies: list[float] = []
    averaged_total_latencies: list[float] = []
    deterministic_outputs = True
    per_query_variability: list[dict[str, Any]] = []

    for question_id, rows in sorted(by_query.items()):
        outputs = {normalize_output(row["model_output_text"]) for row in rows}
        scored_outputs = {normalize_output(row["scored_prediction"]) for row in rows}
        abstentions = {bool(row["abstention_flag"]) for row in rows}
        if len(outputs) > 1 or len(scored_outputs) > 1 or len(abstentions) > 1:
            deterministic_outputs = False

        vlm_latencies = [float(row["vlm_latency_ms"]) for row in rows]
        averaged_vlm_latencies.append(mean(vlm_latencies))
        if policy != "A":
            total_latencies = [float(row["total_pipeline_latency_ms"]) for row in rows]
            averaged_total_latencies.append(mean(total_latencies))

        per_query_variability.append(
            {
                "question_id": question_id,
                "image_id": rows[0]["image_id"],
                "policy": policy,
                "vlm_latency_mean_ms": round(mean(vlm_latencies), 4),
                "vlm_latency_std_ms": round(stdev(vlm_latencies), 4),
                "output_deterministic": len(outputs) == 1,
                "scored_output_deterministic": len(scored_outputs) == 1,
            }
        )

    run_level_vlm_means = [float(r["summary"]["mean_vlm_latency_ms"]) for r in run_summaries]
    run_level_vlm_p50 = [float(r["summary"]["p50_vlm_latency_ms"]) for r in run_summaries]
    run_level_vlm_p95 = [float(r["summary"]["p95_vlm_latency_ms"]) for r in run_summaries]
    run_level_accuracy = [float(r["summary"]["vizwiz_official_accuracy_percent"]) for r in run_summaries]
    run_level_answerable_acc = [
        float(r["summary"]["answerable_accuracy_percent"]) for r in run_summaries
    ]
    run_level_unanswerable_acc = [
        float(r["summary"]["unanswerable_accuracy_percent"]) for r in run_summaries
    ]
    run_level_abst_precision = [float(r["summary"]["abstention_precision"]) for r in run_summaries]
    run_level_abst_recall = [float(r["summary"]["abstention_recall"]) for r in run_summaries]

    summary: dict[str, Any] = {
        "policy": policy,
        "run_count": len(run_dirs),
        "query_count": len(by_query),
        "combined_row_count": len(combined_rows),
        "deterministic_outputs": deterministic_outputs,
        "latency_from_per_query_averages": {
            "mean_vlm_latency_ms": round(mean(averaged_vlm_latencies), 4),
            "p50_vlm_latency_ms": round(percentile(averaged_vlm_latencies, 50), 4),
            "p95_vlm_latency_ms": round(percentile(averaged_vlm_latencies, 95), 4),
            "run_to_run_std_of_mean_vlm_latency_ms": round(stdev(run_level_vlm_means), 4),
            "run_to_run_std_of_p50_vlm_latency_ms": round(stdev(run_level_vlm_p50), 4),
            "run_to_run_std_of_p95_vlm_latency_ms": round(stdev(run_level_vlm_p95), 4),
        },
        "accuracy": {
            "overall_percent": run_level_accuracy[0]
            if deterministic_outputs
            else round(mean(run_level_accuracy), 4),
            "overall_std_percent": 0.0 if deterministic_outputs else round(stdev(run_level_accuracy), 4),
            "answerable_percent": run_level_answerable_acc[0]
            if deterministic_outputs
            else round(mean(run_level_answerable_acc), 4),
            "answerable_std_percent": 0.0
            if deterministic_outputs
            else round(stdev(run_level_answerable_acc), 4),
            "unanswerable_percent": run_level_unanswerable_acc[0]
            if deterministic_outputs
            else round(mean(run_level_unanswerable_acc), 4),
            "unanswerable_std_percent": 0.0
            if deterministic_outputs
            else round(stdev(run_level_unanswerable_acc), 4),
            "run_values_percent": run_level_accuracy,
        },
        "abstention": {
            "precision": run_level_abst_precision[0]
            if deterministic_outputs
            else round(mean(run_level_abst_precision), 6),
            "precision_std": 0.0 if deterministic_outputs else round(stdev(run_level_abst_precision), 6),
            "recall": run_level_abst_recall[0]
            if deterministic_outputs
            else round(mean(run_level_abst_recall), 6),
            "recall_std": 0.0 if deterministic_outputs else round(stdev(run_level_abst_recall), 6),
            "precision_run_values": run_level_abst_precision,
            "recall_run_values": run_level_abst_recall,
        },
        "temperatures": {
            "start": [r["summary"]["temperatures_start"] for r in run_summaries],
            "end": [r["summary"]["temperatures_end"] for r in run_summaries],
        },
        "runs": [
            {
                "run_number": r["run_number"],
                "run_dir": str(run_dirs[r["run_number"] - 1]),
                "summary": r["summary"],
            }
            for r in sorted(run_summaries, key=lambda item: item["run_number"])
        ],
    }

    if policy != "A":
        run_level_total_means = [
            float(r["summary"]["mean_total_pipeline_latency_ms"]) for r in run_summaries
        ]
        run_level_total_p50 = [
            float(r["summary"]["p50_total_pipeline_latency_ms"]) for r in run_summaries
        ]
        run_level_total_p95 = [
            float(r["summary"]["p95_total_pipeline_latency_ms"]) for r in run_summaries
        ]
        summary["latency_from_per_query_averages"].update(
            {
                "mean_total_pipeline_latency_ms": round(mean(averaged_total_latencies), 4),
                "p50_total_pipeline_latency_ms": round(percentile(averaged_total_latencies, 50), 4),
                "p95_total_pipeline_latency_ms": round(percentile(averaged_total_latencies, 95), 4),
                "run_to_run_std_of_mean_total_pipeline_latency_ms": round(
                    stdev(run_level_total_means), 4
                ),
                "run_to_run_std_of_p50_total_pipeline_latency_ms": round(stdev(run_level_total_p50), 4),
                "run_to_run_std_of_p95_total_pipeline_latency_ms": round(stdev(run_level_total_p95), 4),
            }
        )

    return summary, combined_rows


def write_combined_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(path: Path, summaries: dict[str, dict[str, Any]]) -> None:
    first_policy = next(iter(summaries))
    reference = summaries[first_policy]
    lines = [
        "# Repeated Policy Evaluation Summary",
        "",
        f"- Runs per policy: {reference['run_count']}",
        f"- Queries per run: {reference['query_count']}",
        f"- Combined rows: {sum(item['combined_row_count'] for item in summaries.values())}",
        "",
        "",
    ]
    lines.append("| Metric | " + " | ".join(f"Policy {policy}" for policy in summaries) + " |")
    lines.append("|---|" + "|".join("---:" for _ in summaries) + "|")
    metric_rows = [
        ("Deterministic outputs", lambda s: str(s["deterministic_outputs"])),
        ("Overall accuracy (%)", lambda s: str(s["accuracy"]["overall_percent"])),
        ("Answerable accuracy (%)", lambda s: str(s["accuracy"]["answerable_percent"])),
        ("Unanswerable accuracy (%)", lambda s: str(s["accuracy"]["unanswerable_percent"])),
        ("Abstention precision", lambda s: str(s["abstention"]["precision"])),
        ("Abstention recall", lambda s: str(s["abstention"]["recall"])),
        (
            "Mean VLM latency from averaged queries (ms)",
            lambda s: str(s["latency_from_per_query_averages"]["mean_vlm_latency_ms"]),
        ),
        (
            "P50 VLM latency from averaged queries (ms)",
            lambda s: str(s["latency_from_per_query_averages"]["p50_vlm_latency_ms"]),
        ),
        (
            "P95 VLM latency from averaged queries (ms)",
            lambda s: str(s["latency_from_per_query_averages"]["p95_vlm_latency_ms"]),
        ),
        (
            "Mean total pipeline latency from averaged queries (ms)",
            lambda s: str(
                s["latency_from_per_query_averages"].get("mean_total_pipeline_latency_ms", "n/a")
            ),
        ),
        (
            "P50 total pipeline latency from averaged queries (ms)",
            lambda s: str(
                s["latency_from_per_query_averages"].get("p50_total_pipeline_latency_ms", "n/a")
            ),
        ),
        (
            "P95 total pipeline latency from averaged queries (ms)",
            lambda s: str(
                s["latency_from_per_query_averages"].get("p95_total_pipeline_latency_ms", "n/a")
            ),
        ),
    ]
    for label, getter in metric_rows:
        lines.append(
            "| " + label + " | " + " | ".join(getter(summaries[policy]) for policy in summaries) + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    runs_root = args.runs_root.expanduser().resolve()
    out_prefix = args.output_prefix

    policies = [str(policy).strip().upper() for policy in args.policies]
    policy_dirs = {
        policy: sorted(runs_root.glob(f"policy_{policy.lower()}_run*")) for policy in policies
    }
    for policy, dirs in policy_dirs.items():
        if args.runs < 1 or len(dirs) != args.runs:
            raise FileNotFoundError(
                f"Expected {args.runs} run directories for policy {policy} under {runs_root}, found {len(dirs)}"
            )

    summaries: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    expected_ids = None
    for policy, dirs in policy_dirs.items():
        summary, combined_rows = aggregate_policy(policy, dirs)
        ids = {row["question_id"] for row in combined_rows}
        if expected_ids is not None and ids != expected_ids:
            raise ValueError("Policies must be evaluated on the same questions")
        expected_ids = ids
        summaries[policy] = summary
        all_rows.extend(combined_rows)
        (runs_root / f"{out_prefix.lower()}_policy_{policy.lower()}_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    all_rows.sort(key=lambda row: (row["policy"], row["run_number"], row["idx"]))
    write_combined_csv(runs_root / f"{out_prefix.lower()}_all_rows.csv", all_rows)
    write_markdown(runs_root / f"{out_prefix.lower()}_comparison.md", summaries)

    combined = {policy: summaries[policy] for policy in policies}
    (runs_root / f"{out_prefix.lower()}_all_summary.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8"
    )
    print(json.dumps(combined, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
