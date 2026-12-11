"""Tests for YOLO NMS output parser — no hardware required."""

from __future__ import annotations

import numpy as np
from pipeline.yolo_postprocess import (
    BBOX_FIELDS,
    COCO_80_LABELS,
    find_label_index,
    parse_nms_output,
)


def _build_nms_buffer(class_bboxes: dict[int, list[list[float]]], num_classes: int = 80) -> np.ndarray:
    """Build a synthetic NMS float32 buffer.

    class_bboxes: {class_id: [[y1, x1, y2, x2, score], ...]}
    """
    parts: list[float] = []
    for class_id in range(num_classes):
        bbs = class_bboxes.get(class_id, [])
        parts.append(float(len(bbs)))
        for bb in bbs:
            assert len(bb) == BBOX_FIELDS
            parts.extend(bb)
    return np.array(parts, dtype=np.float32)


def test_empty_buffer_returns_zero_detections():
    buf = _build_nms_buffer({}, num_classes=80)
    result = parse_nms_output(buf, num_classes=80)
    assert result["num_detections"] == 0
    assert result["detection_boxes"] == []


def test_single_detection():
    buf = _build_nms_buffer({0: [[0.1, 0.2, 0.5, 0.6, 0.92]]}, num_classes=80)
    result = parse_nms_output(buf, num_classes=80)
    assert result["num_detections"] == 1
    assert result["detection_classes"] == [0]
    assert abs(result["detection_scores"][0] - 0.92) < 1e-4
    box = result["detection_boxes"][0]
    for got, want in zip(box, [0.1, 0.2, 0.5, 0.6]):
        assert abs(got - want) < 1e-4


def test_multiple_classes():
    buf = _build_nms_buffer(
        {
            0: [[0.1, 0.2, 0.5, 0.6, 0.9]],  # person
            56: [[0.3, 0.4, 0.7, 0.8, 0.85]],  # chair
        },
        num_classes=80,
    )
    result = parse_nms_output(buf, num_classes=80)
    assert result["num_detections"] == 2
    assert 0 in result["detection_classes"]
    assert 56 in result["detection_classes"]


def test_score_threshold_filters():
    buf = _build_nms_buffer(
        {0: [[0.1, 0.2, 0.5, 0.6, 0.3], [0.2, 0.3, 0.6, 0.7, 0.8]]},
        num_classes=80,
    )
    result = parse_nms_output(buf, num_classes=80, score_threshold=0.5)
    assert result["num_detections"] == 1
    assert abs(result["detection_scores"][0] - 0.8) < 1e-4


def test_multiple_boxes_per_class():
    buf = _build_nms_buffer(
        {
            0: [
                [0.1, 0.1, 0.3, 0.3, 0.9],
                [0.5, 0.5, 0.7, 0.7, 0.8],
                [0.2, 0.6, 0.4, 0.9, 0.7],
            ]
        },
        num_classes=80,
    )
    result = parse_nms_output(buf, num_classes=80)
    assert result["num_detections"] == 3
    assert all(c == 0 for c in result["detection_classes"])


def test_coco_labels_has_80_entries():
    assert len(COCO_80_LABELS) == 80
    assert COCO_80_LABELS[0] == "person"
    assert COCO_80_LABELS[56] == "chair"
    assert COCO_80_LABELS[79] == "toothbrush"


def test_find_label_index():
    assert find_label_index("person") == 0
    assert find_label_index("Chair") == 56
    assert find_label_index("toothbrush") == 79
    assert find_label_index("unicorn") is None
