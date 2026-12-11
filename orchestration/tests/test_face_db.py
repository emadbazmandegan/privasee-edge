from __future__ import annotations

from pipeline.face_db import FaceDB


def test_enroll_and_match(tmp_path):
    db = FaceDB(tmp_path / "faces")
    db.enroll("Alice", [0.8, 0.1, 0.1])
    db.enroll("Bob", [0.1, 0.8, 0.1])

    name, score = db.match([0.79, 0.11, 0.10], threshold=0.6)
    assert name == "Alice"
    assert score > 0.9


def test_match_rejects_when_similarity_below_threshold(tmp_path):
    db = FaceDB(tmp_path / "faces")
    db.enroll("Alice", [1.0, 0.0, 0.0])

    name, score = db.match([0.0, 1.0, 0.0], threshold=0.8)
    assert name is None
    assert score < 0.2
