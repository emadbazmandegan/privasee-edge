"""Replay scores from a compact, text-free export. Requires only Python 3.11+."""

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

if __package__:
    from .scoring import score_from_matches
else:
    from scoring import score_from_matches

RESULTS = Path(__file__).with_name("results") / "votes.csv"
STRATEGIES = {"A": "Direct", "B": "YOLO objects", "C": "OCR text", "D": "SigLIP2 cues"}
COLUMNS = [
    "answerable",
    "baseline_matches",
    *(f"{p}_answered" for p in STRATEGIES),
    *(f"{p}_matches" for p in STRATEGIES),
    *(f"{p}_ms" for p in STRATEGIES),
]


@dataclass(frozen=True)
class Result:
    policy: str
    overall: float
    answerable: float
    unanswerable: float
    answered: int
    mean_ms: float | None
    higher: int
    lower: int

    def markdown(self) -> str:
        name = (
            f"{self.policy} · {STRATEGIES[self.policy]}"
            if self.policy in STRATEGIES
            else "Always abstain"
        )
        latency = f"{self.mean_ms:,.0f} ms" if self.mean_ms is not None else "—"
        return (
            f"| {name} | {self.overall:.2f}% | "
            f"{self.answerable:.2f}% | {self.unanswerable:.2f}% | {self.answered} | {latency} |"
        )


def summarize(path: Path = RESULTS) -> list[Result]:
    """Each row represents a single question shared by all four strategies."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected vote table header")
        rows = list(reader)
    groups = [row["answerable"] for row in rows]
    if set(groups) != {"0", "1"}:
        raise ValueError("Expected both answerable (1) and unanswerable (0) questions")
    scores = {
        p: [score_from_matches(int(row[f"{p}_matches"])) for row in rows]
        for p in (*STRATEGIES, "baseline")
    }
    results = []
    for policy, values in scores.items():
        baseline = policy == "baseline"
        answered = [0] * len(rows) if baseline else [int(row[f"{policy}_answered"]) for row in rows]
        if not set(answered) <= {0, 1}:
            raise ValueError("Invalid answer indicator")
        latencies = [] if baseline else [float(row[f"{policy}_ms"]) for row in rows]
        if not all(math.isfinite(ms) and ms > 0 for ms in latencies):
            raise ValueError("Expected finite, positive latency")
        pairs = list(zip(values, scores["A"], strict=True))
        results.append(
            Result(
                policy,
                100 * fmean(values),
                100 * fmean(v for v, g in zip(values, groups, strict=True) if g == "1"),
                100 * fmean(v for v, g in zip(values, groups, strict=True) if g == "0"),
                sum(answered),
                fmean(latencies) if latencies else None,
                sum(x > y for x, y in pairs),
                sum(x < y for x, y in pairs),
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, default=RESULTS, nargs="?")
    results = summarize(parser.parse_args().csv)
    print("| Strategy | Overall | Answerable | Unanswerable | Answered | Mean VLM time |")
    print("| :-- | --: | --: | --: | --: | --: |")
    for row in results:
        print(row.markdown())
    print("\nQuestions with a higher / lower score than direct inference")
    for row in results[1:-1]:
        print(f"{STRATEGIES[row.policy]:<14} {row.higher:>3} / {row.lower:>3}")


if __name__ == "__main__":
    main()
