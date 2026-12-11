"""
YOLO detection to speech formatter with direction and anti-spam controls.

This module converts raw object detections into short TTS-friendly alerts such as:
  - "person on your left, near"
  - "chair ahead, far"

The expected raw detection dict format matches the output used by hailo-apps
object detection post-processing:
  {
    "detection_boxes": [...],
    "detection_classes": [...],
    "detection_scores": [...],
    "num_detections": int
  }
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

try:
    import numpy as np
except Exception:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]


DepthHint = str | None


@dataclass(frozen=True)
class SpokenObjectAlert:
    label: str
    direction: str
    score: float
    depth_hint: DepthHint
    priority: int
    text: str


@dataclass
class YoloTTSConfig:
    min_score: float = 0.35
    left_boundary: float = 0.33
    right_boundary: float = 0.66
    max_messages_per_update: int = 1
    min_global_interval_s: float = 0.8
    per_object_cooldown_s: float = 3.0
    announce_clear_path: bool = False
    clear_path_interval_s: float = 20.0
    bbox_format: str = "yxyx"  # "yxyx" (hailo postprocess) or "xyxy"
    depth_near_is_small: bool = True
    depth_region_percentile: float = 15.0
    depth_very_close_percentile: float = 20.0
    depth_near_percentile: float = 45.0
    depth_mid_percentile: float = 70.0
    depth_size_fusion_weight: float = 0.65
    guard_extreme_depth_with_size: bool = True
    class_priority: dict[str, int] = field(
        default_factory=lambda: {
            "person": 0,
            "bicycle": 0,
            "car": 0,
            "motorcycle": 0,
            "bus": 0,
            "truck": 0,
            "chair": 1,
            "couch": 1,
            "bench": 1,
            "cell phone": 1,
            "dog": 1,
        }
    )


@dataclass
class _Candidate:
    label: str
    direction: str
    score: float
    depth_hint: DepthHint
    priority: int
    key: str
    text: str


class YoloTTSGuide:
    """
    Convert detections to compact spoken guidance.

    Use `build_alerts_from_hailo()` to get text alerts.
    Use `speak_from_hailo()` to generate and dispatch alerts to a TTS callback.
    """

    _DIRECTION_LABEL = {"left": "on your left", "center": "ahead", "right": "on your right"}
    _HINT_ORDER = {"very close": 0, "near": 1, "mid-range": 2, "far": 3, None: 4}
    _HINT_TO_RANK = {"very close": 0, "near": 1, "mid-range": 2, "far": 3}
    _RANK_TO_HINT = {0: "very close", 1: "near", 2: "mid-range", 3: "far"}

    def __init__(
        self,
        speak_fn: Callable[[str, int], None] | None = None,
        config: YoloTTSConfig | None = None,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        self._speak_fn = speak_fn
        self.config = config or YoloTTSConfig()
        self._now = now_fn or time.monotonic
        self._last_emit_at = 0.0
        self._last_clear_path_at = 0.0
        self._per_object_last_emit: dict[str, float] = {}

    def build_alerts_from_hailo(
        self,
        detections: dict[str, Any],
        labels: Sequence[str],
        *,
        depth_map: Any | None = None,
        frame_shape: tuple[int, int] | None = None,
        bbox_format: str | None = None,
    ) -> list[SpokenObjectAlert]:
        """
        Generate a list of speech alerts from raw detections.

        Args:
            detections: Dict with detection_boxes/classes/scores/num_detections.
            labels: Class-id -> label mapping.
            depth_map: Optional depth map aligned to the frame.
            frame_shape: Optional (height, width) of the input frame.
            bbox_format: Override bbox format; default from config.
        """
        raw_candidates = self._extract_candidates(
            detections=detections,
            labels=labels,
            depth_map=depth_map,
            frame_shape=frame_shape,
            bbox_format=bbox_format or self.config.bbox_format,
        )
        now = self._now()
        selected = self._filter_with_rate_limits(raw_candidates, now=now)

        if selected:
            return [
                SpokenObjectAlert(
                    label=c.label,
                    direction=c.direction,
                    score=c.score,
                    depth_hint=c.depth_hint,
                    priority=c.priority,
                    text=c.text,
                )
                for c in selected
            ]

        if self.config.announce_clear_path and not raw_candidates:
            if now - self._last_clear_path_at >= self.config.clear_path_interval_s:
                self._last_clear_path_at = now
                self._last_emit_at = now
                return [
                    SpokenObjectAlert(
                        label="clear path",
                        direction="center",
                        score=1.0,
                        depth_hint=None,
                        priority=2,
                        text="clear path",
                    )
                ]
        return []

    def speak_from_hailo(
        self,
        detections: dict[str, Any],
        labels: Sequence[str],
        *,
        depth_map: Any | None = None,
        frame_shape: tuple[int, int] | None = None,
        bbox_format: str | None = None,
    ) -> list[SpokenObjectAlert]:
        """
        Build alerts and dispatch them to the configured TTS callback.
        """
        alerts = self.build_alerts_from_hailo(
            detections=detections,
            labels=labels,
            depth_map=depth_map,
            frame_shape=frame_shape,
            bbox_format=bbox_format,
        )
        if self._speak_fn is not None:
            for alert in alerts:
                self._speak_fn(alert.text, alert.priority)
        return alerts

    def _extract_candidates(
        self,
        *,
        detections: dict[str, Any],
        labels: Sequence[str],
        depth_map: Any | None,
        frame_shape: tuple[int, int] | None,
        bbox_format: str,
    ) -> list[_Candidate]:
        boxes = detections.get("detection_boxes", []) or []
        class_ids = detections.get("detection_classes", []) or []
        scores = detections.get("detection_scores", []) or []

        n = int(detections.get("num_detections", 0))
        n = min(n, len(boxes), len(class_ids), len(scores))
        if n <= 0:
            return []

        converted_boxes = [self._box_to_xyxy(boxes[i], bbox_format=bbox_format) for i in range(n)]
        width_ref = self._resolve_width_reference(converted_boxes, frame_shape)

        candidates: list[_Candidate] = []
        for i in range(n):
            score = float(scores[i])
            if score < self.config.min_score:
                continue

            class_id = int(class_ids[i])
            label = labels[class_id] if 0 <= class_id < len(labels) else f"class_{class_id}"
            bbox = converted_boxes[i]

            direction = self._direction_from_bbox(bbox, width_ref)
            depth_hint = self._depth_hint(
                bbox_xyxy=bbox,
                depth_map=depth_map,
                frame_shape=frame_shape,
            )
            size_hint = self._size_hint_from_bbox(bbox_xyxy=bbox, frame_shape=frame_shape)
            depth_hint = self._merge_hints(depth_hint=depth_hint, size_hint=size_hint)
            priority = self._priority_from_hint(depth_hint)
            text = self._format_alert_text(label=label, direction=direction, depth_hint=depth_hint)

            candidates.append(
                _Candidate(
                    label=label,
                    direction=direction,
                    score=score,
                    depth_hint=depth_hint,
                    priority=priority,
                    key=f"{label}:{direction}",
                    text=text,
                )
            )

        candidates.sort(
            key=lambda c: (
                self.config.class_priority.get(c.label, 3),
                self._HINT_ORDER.get(c.depth_hint, 4),
                -c.score,
            )
        )
        return candidates

    def _filter_with_rate_limits(self, candidates: list[_Candidate], *, now: float) -> list[_Candidate]:
        selected: list[_Candidate] = []

        for c in candidates:
            if len(selected) >= self.config.max_messages_per_update:
                break

            urgent = c.priority == 0

            if not urgent and (now - self._last_emit_at) < self.config.min_global_interval_s:
                continue

            last_by_key = self._per_object_last_emit.get(c.key, 0.0)
            if not urgent and (now - last_by_key) < self.config.per_object_cooldown_s:
                continue

            selected.append(c)
            self._last_emit_at = now
            self._per_object_last_emit[c.key] = now

        return selected

    def _box_to_xyxy(
        self, box_like: Sequence[float], *, bbox_format: str
    ) -> tuple[float, float, float, float]:
        if len(box_like) < 4:
            raise ValueError("Expected bbox with at least 4 values.")

        a, b, c, d = (float(box_like[0]), float(box_like[1]), float(box_like[2]), float(box_like[3]))
        if bbox_format == "xyxy":
            x1, y1, x2, y2 = a, b, c, d
        elif bbox_format == "yxyx":
            y1, x1, y2, x2 = a, b, c, d
        else:
            raise ValueError("bbox_format must be 'xyxy' or 'yxyx'.")

        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    @staticmethod
    def _resolve_width_reference(
        boxes_xyxy: list[tuple[float, float, float, float]],
        frame_shape: tuple[int, int] | None,
    ) -> float:
        if frame_shape is not None:
            return float(frame_shape[1])
        if not boxes_xyxy:
            return 1.0
        finite_x2 = [x2 for (_x1, _y1, x2, _y2) in boxes_xyxy if math.isfinite(x2)]
        if not finite_x2:
            return 1.0
        max_x = max(finite_x2)
        if max_x <= 1.5:
            return 1.0
        return max(1.0, max_x)

    def _direction_from_bbox(
        self, bbox_xyxy: tuple[float, float, float, float], width_ref: float
    ) -> str:
        x1, _y1, x2, _y2 = bbox_xyxy
        x_center = (x1 + x2) * 0.5
        ratio = x_center / max(width_ref, 1.0)
        if ratio < self.config.left_boundary:
            return "left"
        if ratio > self.config.right_boundary:
            return "right"
        return "center"

    def _depth_hint(
        self,
        *,
        bbox_xyxy: tuple[float, float, float, float],
        depth_map: Any | None,
        frame_shape: tuple[int, int] | None,
    ) -> DepthHint:
        if np is not None:
            arr = self._coerce_depth_array(depth_map)
            if arr is not None:
                return self._depth_hint_numpy(
                    bbox_xyxy=bbox_xyxy,
                    depth2d=arr,
                    frame_shape=frame_shape,
                )

        depth2d = self._coerce_depth_grid(depth_map)
        if depth2d is None:
            return None

        finite = [v for row in depth2d for v in row if math.isfinite(v)]
        if not finite:
            return None

        map_h = len(depth2d)
        map_w = len(depth2d[0])
        x1, y1, x2, y2 = self._bbox_in_map_space(
            bbox_xyxy=bbox_xyxy,
            map_shape=(map_h, map_w),
            frame_shape=frame_shape,
        )
        if x2 <= x1 or y2 <= y1:
            return None

        patch_finite: list[float] = []
        for yy in range(y1, y2):
            for xx in range(x1, x2):
                val = depth2d[yy][xx]
                if math.isfinite(val):
                    patch_finite.append(val)
        if not patch_finite:
            return None

        rep = self._percentile(patch_finite, self.config.depth_region_percentile)
        q_very, q_near, q_mid = self._depth_threshold_percentiles()
        p_very = self._percentile(finite, q_very)
        p_near = self._percentile(finite, q_near)
        p_mid = self._percentile(finite, q_mid)

        if self.config.depth_near_is_small:
            if rep <= p_very:
                return "very close"
            if rep <= p_near:
                return "near"
            if rep <= p_mid:
                return "mid-range"
            return "far"

        if rep >= p_mid:
            return "very close"
        if rep >= p_near:
            return "near"
        if rep >= p_very:
            return "mid-range"
        return "far"

    def _depth_threshold_percentiles(self) -> tuple[float, float, float]:
        p_very = max(0.0, min(100.0, float(self.config.depth_very_close_percentile)))
        p_near = max(0.0, min(100.0, float(self.config.depth_near_percentile)))
        p_mid = max(0.0, min(100.0, float(self.config.depth_mid_percentile)))
        if p_near <= p_very:
            p_near = min(100.0, p_very + 1.0)
        if p_mid <= p_near:
            p_mid = min(100.0, p_near + 1.0)
        return p_very, p_near, p_mid

    def _merge_hints(self, *, depth_hint: DepthHint, size_hint: DepthHint) -> DepthHint:
        if depth_hint is None:
            return size_hint
        if size_hint is None:
            return depth_hint

        d_rank = self._HINT_TO_RANK.get(depth_hint)
        s_rank = self._HINT_TO_RANK.get(size_hint)
        if d_rank is None:
            return size_hint
        if s_rank is None:
            return depth_hint

        w = max(0.0, min(1.0, float(self.config.depth_size_fusion_weight)))
        merged_rank = int(round((w * d_rank) + ((1.0 - w) * s_rank)))

        if self.config.guard_extreme_depth_with_size and abs(d_rank - s_rank) >= 2 and merged_rank == 0:
            merged_rank = 1

        return self._RANK_TO_HINT.get(merged_rank, depth_hint)

    @staticmethod
    def _coerce_depth_array(depth_map: Any | None):
        if np is None or depth_map is None:
            return None
        try:
            arr = np.asarray(depth_map).squeeze()
        except Exception:
            return None
        if arr.size == 0 or arr.ndim != 2:
            return None
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32, copy=False)
        return arr

    def _depth_hint_numpy(
        self,
        *,
        bbox_xyxy: tuple[float, float, float, float],
        depth2d: Any,
        frame_shape: tuple[int, int] | None,
    ) -> DepthHint:
        finite = depth2d[np.isfinite(depth2d)]
        if finite.size == 0:
            return None

        map_h, map_w = depth2d.shape
        x1, y1, x2, y2 = self._bbox_in_map_space(
            bbox_xyxy=bbox_xyxy,
            map_shape=(int(map_h), int(map_w)),
            frame_shape=frame_shape,
        )
        if x2 <= x1 or y2 <= y1:
            return None

        patch = depth2d[y1:y2, x1:x2]
        patch_finite = patch[np.isfinite(patch)]
        if patch_finite.size == 0:
            return None

        rep = float(np.percentile(patch_finite, self.config.depth_region_percentile))
        q_very, q_near, q_mid = self._depth_threshold_percentiles()
        p_very, p_near, p_mid = (float(v) for v in np.percentile(finite, [q_very, q_near, q_mid]))

        if self.config.depth_near_is_small:
            if rep <= p_very:
                return "very close"
            if rep <= p_near:
                return "near"
            if rep <= p_mid:
                return "mid-range"
            return "far"

        if rep >= p_mid:
            return "very close"
        if rep >= p_near:
            return "near"
        if rep >= p_very:
            return "mid-range"
        return "far"

    @staticmethod
    def _coerce_depth_grid(depth_map: Any | None) -> list[list[float]] | None:
        if depth_map is None:
            return None

        if np is not None:
            try:
                arr = np.asarray(depth_map).squeeze()
                if arr.size == 0 or arr.ndim != 2:
                    return None
                return arr.astype(np.float32).tolist()
            except Exception:
                pass

        if not isinstance(depth_map, (list, tuple)) or not depth_map:
            return None
        if not isinstance(depth_map[0], (list, tuple)) or not depth_map[0]:
            return None

        rows: list[list[float]] = []
        width = len(depth_map[0])
        for row in depth_map:
            if not isinstance(row, (list, tuple)) or len(row) != width:
                return None
            rows.append([float(v) for v in row])
        return rows

    @staticmethod
    def _percentile(values: Sequence[float], pct: float) -> float:
        if not values:
            return 0.0
        vals = sorted(float(v) for v in values)
        if len(vals) == 1:
            return vals[0]
        q = max(0.0, min(100.0, pct)) / 100.0
        idx = (len(vals) - 1) * q
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return vals[lo]
        frac = idx - lo
        return vals[lo] * (1.0 - frac) + vals[hi] * frac

    def _bbox_in_map_space(
        self,
        *,
        bbox_xyxy: tuple[float, float, float, float],
        map_shape: tuple[int, int],
        frame_shape: tuple[int, int] | None,
    ) -> tuple[int, int, int, int]:
        map_h, map_w = map_shape
        x1, y1, x2, y2 = bbox_xyxy

        looks_normalized = (
            0.0 <= x1 <= 1.5 and 0.0 <= x2 <= 1.5 and 0.0 <= y1 <= 1.5 and 0.0 <= y2 <= 1.5
        )
        if looks_normalized:
            mx1 = int(round(x1 * map_w))
            mx2 = int(round(x2 * map_w))
            my1 = int(round(y1 * map_h))
            my2 = int(round(y2 * map_h))
        elif frame_shape is not None and frame_shape[0] > 0 and frame_shape[1] > 0:
            fh, fw = frame_shape
            sx = map_w / float(fw)
            sy = map_h / float(fh)
            mx1 = int(round(x1 * sx))
            mx2 = int(round(x2 * sx))
            my1 = int(round(y1 * sy))
            my2 = int(round(y2 * sy))
        else:
            mx1, mx2 = int(round(x1)), int(round(x2))
            my1, my2 = int(round(y1)), int(round(y2))

        mx1 = max(0, min(map_w - 1, mx1))
        mx2 = max(0, min(map_w, mx2))
        my1 = max(0, min(map_h - 1, my1))
        my2 = max(0, min(map_h, my2))
        return (min(mx1, mx2), min(my1, my2), max(mx1, mx2), max(my1, my2))

    @staticmethod
    def _size_hint_from_bbox(
        bbox_xyxy: tuple[float, float, float, float],
        frame_shape: tuple[int, int] | None,
    ) -> DepthHint:
        x1, y1, x2, y2 = bbox_xyxy
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        area = w * h

        if frame_shape is not None and frame_shape[0] > 0 and frame_shape[1] > 0:
            area_ratio = area / float(frame_shape[0] * frame_shape[1])
        elif 0.0 <= x1 <= 1.5 and 0.0 <= y1 <= 1.5 and 0.0 <= x2 <= 1.5 and 0.0 <= y2 <= 1.5:
            area_ratio = area
        else:
            return None

        if area_ratio >= 0.20:
            return "very close"
        if area_ratio >= 0.08:
            return "near"
        if area_ratio >= 0.03:
            return "mid-range"
        return "far"

    @staticmethod
    def _priority_from_hint(depth_hint: DepthHint) -> int:
        if depth_hint == "very close":
            return 0
        if depth_hint == "near":
            return 1
        return 2

    def _format_alert_text(self, *, label: str, direction: str, depth_hint: DepthHint) -> str:
        phrase = f"{label} {self._DIRECTION_LABEL[direction]}"
        if depth_hint:
            phrase = f"{phrase}, {depth_hint}"
        return phrase
