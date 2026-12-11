import csv
from collections import Counter
from pathlib import Path

import pytest

from benchmarks.vizwiz.export_votes import export
from benchmarks.vizwiz.replay import COLUMNS, RESULTS, summarize
from benchmarks.vizwiz.scoring import normalize_prediction, score_from_matches, vizwiz_accuracy_single


@pytest.mark.parametrize("votes", range(11))
def test_ten_leave_one_out_votes(votes):
    answers = ["white"] * votes + ["red"] * (10 - votes)
    folds = [answers[:i] + answers[i + 1 :] for i in range(10)]
    expected = sum(min(1, fold.count("white") / 3) for fold in folds) / 10
    assert vizwiz_accuracy_single("The WHITE!", answers) == pytest.approx(expected)


def test_only_prediction_is_normalized():
    assert normalize_prediction("The TWO, cats!") == "2 cats"
    assert normalize_prediction("2,000.5") == "2000.5"
    assert normalize_prediction("dont") == "don’t"
    assert vizwiz_accuracy_single("two", ["two"] * 9 + ["2"]) == 0.3


def test_reject_invalid_vote_counts():
    with pytest.raises(ValueError):
        vizwiz_accuracy_single("white", ["white"] * 9)
    for votes in (-1, 11):
        with pytest.raises(ValueError):
            score_from_matches(votes)


def test_replay_preserves_reference_results():
    with RESULTS.open(encoding="utf-8", newline="") as f:
        table = csv.DictReader(f)
        assert table.fieldnames == COLUMNS
        assert Counter(row["answerable"] for row in table) == {"1": 678, "0": 322}
    rows = summarize()
    assert [round(r.overall, 2) for r in rows] == [54.54, 50.64, 54.17, 53.11, 53.58]
    assert [round(r.mean_ms) for r in rows[:-1]] == [1591, 1645, 1581, 1588]
    assert [r.answered for r in rows] == [66, 208, 127, 114, 0]
    assert (rows[2].higher, rows[2].lower) == (27, 35)


def test_export_numeric_only_and_reject_inconsistent_repeats(tmp_path):
    source = tmp_path / "private.csv"
    rows = [
        dict(
            policy=policy,
            question_id="private-id",
            answerability_label="answerable",
            scored_prediction="private",
            ground_truth_answers=repr(["private"] * 10),
            run_number=number,
            vlm_latency_ms=10 * number,
        )
        for policy in "ABCD"
        for number in range(1, 4)
    ]

    def write_rows():
        with source.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_rows()
    clean = tmp_path / "clean.csv"
    export(source, clean)
    assert "private" not in clean.read_text()
    assert clean.read_text().splitlines()[1] == "1,0,1,1,1,1,10,10,10,10,20.0,20.0,20.0,20.0"
    rows[-1]["scored_prediction"] = "different"
    write_rows()
    with pytest.raises(ValueError, match="non-identical"):
        export(source, tmp_path / "inconsistent.csv")
    rows.pop()
    write_rows()
    with pytest.raises(ValueError, match="Missing"):
        export(source, tmp_path / "missing.csv")


def test_readme_table_matches_archived_results():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    for result in summarize():
        assert result.markdown() in readme
