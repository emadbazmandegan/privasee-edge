"""Convert private repeat-run CSVs to numeric votes. No raw sample fields are exported."""

import argparse
import ast
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

if __package__:
    from .replay import COLUMNS, STRATEGIES
    from .scoring import count_matches
else:
    from replay import COLUMNS, STRATEGIES
    from scoring import count_matches


def export(source: Path, destination: Path, repeats: int = 3) -> None:
    groups = defaultdict(list)
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["question_id"]].append(row)
    if not groups or repeats < 1:
        raise ValueError("Expected at least one question and one run")

    output = []
    for rows in groups.values():
        label = rows[0]["answerability_label"]
        targets = sorted(ast.literal_eval(rows[0]["ground_truth_answers"]))
        if label not in {"answerable", "unanswerable"}:
            raise ValueError("Unknown answerability label")
        if any(
            row["policy"] not in STRATEGIES
            or row["answerability_label"] != label
            or sorted(ast.literal_eval(row["ground_truth_answers"])) != targets
            for row in rows
        ):
            raise ValueError("Invalid policy or mismatched annotations")
        record = {
            "answerable": int(label == "answerable"),
            "baseline_matches": count_matches("unanswerable", targets),
        }
        for policy in STRATEGIES:
            runs = [row for row in rows if row["policy"] == policy]
            predictions = {r["scored_prediction"] for r in runs}
            if sorted(int(r["run_number"]) for r in runs) != list(range(1, repeats + 1)):
                raise ValueError("Missing or duplicate repeat")
            if len(predictions) != 1:
                raise ValueError("Cannot collapse non-identical predictions")
            latencies = [float(r["vlm_latency_ms"]) for r in runs]
            if not all(math.isfinite(ms) and ms > 0 for ms in latencies):
                raise ValueError("Invalid VLM latency")
            prediction = predictions.pop()
            record[f"{policy}_matches"] = count_matches(prediction, targets)
            record[f"{policy}_answered"] = int(prediction != "unanswerable")
            record[f"{policy}_ms"] = round(fmean(latencies), 3)
        output.append(record)
    # Sorting by the numeric fields discards the source order and sample identifiers.
    with destination.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(output, key=lambda record: tuple(record[k] for k in COLUMNS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    export(args.source, args.destination, args.repeats)
