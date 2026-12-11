"""
Simple face embedding storage and matching.

Embeddings are stored as JSON files in models/faces. This keeps the MVP easy
to inspect and avoids any external database dependency.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

_SAFE_NAME_RE = re.compile(r"[^a-z0-9_-]+")


@dataclass
class FaceRecord:
    name: str
    embedding: list[float]
    created_at: str


class FaceDB:
    def __init__(self, faces_dir: Path) -> None:
        self.faces_dir = Path(faces_dir)
        self.faces_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _normalize_name(name: str) -> str:
        return _SAFE_NAME_RE.sub("_", name.strip().lower()).strip("_")

    def _record_path(self, name: str) -> Path:
        normalized = self._normalize_name(name)
        if not normalized:
            raise ValueError("Face name must contain at least one alphanumeric character.")
        return self.faces_dir / f"{normalized}.json"

    def enroll(self, name: str, embedding: Iterable[float]) -> Path:
        emb = [float(v) for v in embedding]
        if not emb:
            raise ValueError("Embedding cannot be empty.")
        rec = FaceRecord(
            name=name.strip(),
            embedding=emb,
            created_at=datetime.now(UTC).isoformat(),
        )
        path = self._record_path(name)
        path.write_text(json.dumps(rec.__dict__, indent=2), encoding="utf-8")
        return path

    def list_records(self) -> list[FaceRecord]:
        out: list[FaceRecord] = []
        for path in sorted(self.faces_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                out.append(
                    FaceRecord(
                        name=str(payload["name"]),
                        embedding=[float(v) for v in payload["embedding"]],
                        created_at=str(payload.get("created_at", "")),
                    )
                )
            except (KeyError, ValueError, TypeError, json.JSONDecodeError):
                continue
        return out

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        if len(left) != len(right):
            return -1.0
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(a * a for a in left))
        right_norm = math.sqrt(sum(b * b for b in right))
        denom = left_norm * right_norm
        if denom == 0:
            return -1.0
        return dot / denom

    def match(self, embedding: Iterable[float], threshold: float = 0.62) -> tuple[str | None, float]:
        probe = [float(v) for v in embedding]
        if not probe:
            return None, -1.0

        best_name: str | None = None
        best_score = -1.0
        for rec in self.list_records():
            score = self._cosine_similarity(probe, rec.embedding)
            if score > best_score:
                best_name = rec.name
                best_score = score

        if best_score >= threshold:
            return best_name, best_score
        return None, best_score
