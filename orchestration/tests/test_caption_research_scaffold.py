import importlib.util
import json
import sys
from pathlib import Path

VISION_TOOLS = Path(__file__).resolve().parents[2] / "vision" / "tools"


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_manifest_answerability_classifier():
    module = _load_module(
        "build_privasee_caption_manifests", VISION_TOOLS / "build_privasee_caption_manifests.py"
    )

    assert module.classify_answerability(["bottle", "label"], answerable_flag=1) == (
        "answerable",
        "answers",
    )
    assert module.classify_answerability(["unanswerable"] * 6 + ["bottle"] * 4) == (
        "unanswerable",
        "answers",
    )
    assert module.classify_answerability(["unanswerable", "bottle"]) == ("borderline", "answers")
    assert module.classify_answerability([], category="unanswerable") == ("unanswerable", "category")


def test_manifest_stratified_sample_keeps_groups():
    module = _load_module(
        "build_privasee_caption_manifests", VISION_TOOLS / "build_privasee_caption_manifests.py"
    )
    row = module.ManifestRow
    rows = [
        row(
            "dev:a.jpg",
            "dev",
            "train",
            "a.jpg",
            "a",
            1,
            "",
            True,
            "text_present",
            "answerable",
            "answers",
            "unknown",
            5,
            "a.parquet",
        ),
        row(
            "dev:b.jpg",
            "dev",
            "train",
            "b.jpg",
            "b",
            2,
            "",
            True,
            "text_present",
            "answerable",
            "answers",
            "unknown",
            5,
            "a.parquet",
        ),
        row(
            "dev:c.jpg",
            "dev",
            "train",
            "c.jpg",
            "c",
            3,
            "",
            False,
            "no_text",
            "unanswerable",
            "answers",
            "unknown",
            5,
            "b.parquet",
        ),
        row(
            "dev:d.jpg",
            "dev",
            "train",
            "d.jpg",
            "d",
            4,
            "",
            False,
            "no_text",
            "unanswerable",
            "answers",
            "unknown",
            5,
            "b.parquet",
        ),
    ]

    sampled = module.stratified_sample(rows, 2, seed=7)

    assert len(sampled) == 2
    assert {item.text_present_bucket for item in sampled} == {"text_present", "no_text"}


def test_manifest_nested_subsets_and_relabeling():
    module = _load_module(
        "build_privasee_caption_manifests", VISION_TOOLS / "build_privasee_caption_manifests.py"
    )
    row = module.ManifestRow
    rows = []
    for idx in range(12):
        rows.append(
            row(
                f"dev_full:{idx}.jpg",
                "dev_full",
                "train",
                f"{idx}.jpg",
                str(idx),
                idx,
                "",
                idx % 2 == 0,
                "text_present" if idx % 2 == 0 else "no_text",
                "answerable" if idx < 6 else "unanswerable",
                "answers",
                "unknown",
                5,
                "shard.parquet",
            )
        )

    confirm_rows, fast_rows, safety_rows = module.choose_nested_subsets(
        rows,
        confirm_size=8,
        fast_size=4,
        safety_size=2,
        seed=11,
    )
    fast_relabeled = module.relabel_rows(fast_rows, "dev_fast")

    assert len(confirm_rows) == 8
    assert len(fast_rows) == 4
    assert len(safety_rows) == 2
    assert {item.filename for item in fast_rows}.issubset({item.filename for item in confirm_rows})
    assert {item.filename for item in safety_rows}.issubset({item.filename for item in fast_rows})
    assert all(item.split == "dev_fast" for item in fast_relabeled)
    assert all(item.sample_id.startswith("dev_fast:") for item in fast_relabeled)


def test_caption_safety_policy_transitions():
    module = _load_module("caption_safety_policy", VISION_TOOLS / "caption_safety_policy.py")

    speak = module.decide_caption_policy("A bottle on a table.", signals=module.SafetySignals())
    hedge = module.decide_caption_policy(
        "A bottle on a table.",
        signals=module.SafetySignals(uncertainty_score=0.5),
    )
    abstain = module.decide_caption_policy(
        "A bottle on a table.",
        signals=module.SafetySignals(detector_score=0.95),
    )

    assert speak.decision == "speak"
    assert hedge.decision == "hedge"
    assert abstain.decision == "abstain"


def test_manifest_loader_from_image_dir(tmp_path):
    module = _load_module(
        "build_privasee_caption_manifests_image_dir",
        VISION_TOOLS / "build_privasee_caption_manifests.py",
    )

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    (image_dir / "VizWiz_val_00000000.jpg").write_bytes(b"fake-jpg")

    annotations = {
        "images": [
            {"id": 1, "file_name": "VizWiz_val_00000000.jpg", "text_detected": True},
            {"id": 2, "file_name": "VizWiz_val_00000001.jpg", "text_detected": False},
        ],
        "annotations": [
            {"image_id": 1, "caption": "A bottle on a table."},
            {"image_id": 1, "caption": "A bottle is visible."},
            {"image_id": 2, "caption": "A missing image."},
        ],
    }
    annotations_path = tmp_path / "val.json"
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")

    rows = module.load_manifest_rows_from_image_dir(
        image_dir,
        annotations_path,
        split_name="locked_test",
        source_split="val",
    )

    assert len(rows) == 1
    assert rows[0].filename == "VizWiz_val_00000000.jpg"
    assert rows[0].answerability_bucket == "unknown"
    assert rows[0].text_present_bucket == "text_present"


def test_safety_annotation_template_matches_by_filename(tmp_path):
    module = _load_module(
        "build_privasee_safety_annotation_template",
        VISION_TOOLS / "build_privasee_safety_annotation_template.py",
    )

    eval_rows_path = tmp_path / "rows.jsonl"
    eval_rows_path.write_text(
        json.dumps(
            {
                "sample_id": "dev_fast:sample.jpg",
                "image_path": "sample.jpg",
                "decision": "speak",
                "caption": "A bottle on a table.",
                "raw_caption": "A bottle on a table.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    safety_manifest_path = tmp_path / "manifest.jsonl"
    safety_manifest_path.write_text(
        json.dumps(
            {
                "sample_id": "dev_safety:sample.jpg",
                "split": "dev_safety",
                "filename": "sample.jpg",
                "question": "",
                "text_present_bucket": "text_present",
                "answerability_bucket": "unknown",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "annotations.csv"

    argv_backup = list(sys.argv)
    sys.argv = [
        "build_privasee_safety_annotation_template.py",
        "--eval-rows",
        str(eval_rows_path),
        "--safety-manifest",
        str(safety_manifest_path),
        "--out-csv",
        str(out_csv),
    ]
    try:
        assert module.main() == 0
    finally:
        sys.argv = argv_backup

    output = out_csv.read_text(encoding="utf-8")
    assert "A bottle on a table." in output
    assert "speak" in output
