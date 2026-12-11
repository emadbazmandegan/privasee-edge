"""
Parse HailoRT NMS output tensors into the detection dict format expected by
YoloTTSGuide.

HailoRT NMS output format (FLOAT32):
    For each class (0 .. num_classes-1):
        float32 bbox_count
        For each bbox (0 .. bbox_count-1):
            float32 y_min, x_min, y_max, x_max, score
    Classes are packed sequentially (variable length per class).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

# fmt: off
COCO_80_LABELS: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]
# fmt: on

BBOX_FIELDS = 5  # y_min, x_min, y_max, x_max, score


def parse_nms_output(
    raw_buffer: np.ndarray,
    num_classes: int = 80,
    score_threshold: float = 0.0,
) -> dict[str, Any]:
    """Parse a flat float32 NMS buffer into the detection dict format.

    Args:
        raw_buffer: Flat float32 numpy array from HailoRT NMS output.
        num_classes: Number of object classes in the model.
        score_threshold: Minimum confidence to include a detection.

    Returns:
        Dict with keys: detection_boxes (list of [y1,x1,y2,x2]),
        detection_classes (list of int), detection_scores (list of float),
        num_detections (int).
    """
    buf = raw_buffer.astype(np.float32, copy=False).ravel()
    offset = 0
    total = buf.shape[0]

    boxes: list[list[float]] = []
    classes: list[int] = []
    scores: list[float] = []

    for class_id in range(num_classes):
        if offset >= total:
            break

        bbox_count = int(buf[offset])
        offset += 1

        if bbox_count <= 0:
            continue

        for _ in range(bbox_count):
            if offset + BBOX_FIELDS > total:
                break
            y_min = float(buf[offset])
            x_min = float(buf[offset + 1])
            y_max = float(buf[offset + 2])
            x_max = float(buf[offset + 3])
            score = float(buf[offset + 4])
            offset += BBOX_FIELDS

            if score < score_threshold:
                continue

            boxes.append([y_min, x_min, y_max, x_max])
            classes.append(class_id)
            scores.append(score)

    return {
        "detection_boxes": boxes,
        "detection_classes": classes,
        "detection_scores": scores,
        "num_detections": len(boxes),
    }


def find_label_index(target: str, labels: Sequence[str] = COCO_80_LABELS) -> int | None:
    """Return the index of *target* in *labels*, case-insensitive, or None."""
    target_lower = target.strip().lower()
    for i, label in enumerate(labels):
        if label == target_lower:
            return i
    return None
