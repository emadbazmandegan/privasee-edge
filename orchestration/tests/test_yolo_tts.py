from __future__ import annotations

from pipeline.yolo_tts import YoloTTSConfig, YoloTTSGuide


class _FakeSpeaker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def speak(self, text: str, priority: int = 1) -> None:
        self.calls.append((text, priority))


class _Clock:
    def __init__(self, t0: float = 100.0) -> None:
        self.t = t0

    def now(self) -> float:
        return self.t

    def step(self, dt: float) -> None:
        self.t += dt


def _det(boxes, classes, scores):
    return {
        "detection_boxes": boxes,
        "detection_classes": classes,
        "detection_scores": scores,
        "num_detections": len(boxes),
    }


def test_direction_mapping_from_yxyx_boxes():
    labels = ["person", "chair"]
    guide = YoloTTSGuide(
        config=YoloTTSConfig(
            min_score=0.1,
            max_messages_per_update=3,
            min_global_interval_s=0.0,
            per_object_cooldown_s=0.0,
        )
    )
    detections = _det(
        boxes=[
            [20, 5, 80, 25],  # left
            [20, 40, 80, 60],  # center
            [20, 70, 80, 95],  # right
        ],
        classes=[0, 0, 0],
        scores=[0.9, 0.8, 0.7],
    )

    alerts = guide.build_alerts_from_hailo(detections, labels, frame_shape=(100, 100))
    directions = {a.direction for a in alerts}
    assert directions == {"left", "center", "right"}


def test_score_threshold_filters_low_confidence():
    labels = ["person"]
    guide = YoloTTSGuide(config=YoloTTSConfig(min_score=0.5, max_messages_per_update=2))
    detections = _det(
        boxes=[[10, 10, 90, 90], [10, 10, 80, 80]],
        classes=[0, 0],
        scores=[0.49, 0.9],
    )

    alerts = guide.build_alerts_from_hailo(detections, labels, frame_shape=(100, 100))
    assert len(alerts) == 1
    assert alerts[0].score == 0.9


def test_per_object_cooldown_blocks_repeated_callout():
    labels = ["chair"]
    clock = _Clock()
    guide = YoloTTSGuide(
        config=YoloTTSConfig(
            min_score=0.1,
            per_object_cooldown_s=3.0,
            min_global_interval_s=0.0,
            max_messages_per_update=1,
        ),
        now_fn=clock.now,
    )
    detections = _det(boxes=[[10, 5, 90, 25]], classes=[0], scores=[0.95])

    first = guide.build_alerts_from_hailo(detections, labels, frame_shape=(100, 100))
    second = guide.build_alerts_from_hailo(detections, labels, frame_shape=(100, 100))
    clock.step(3.1)
    third = guide.build_alerts_from_hailo(detections, labels, frame_shape=(100, 100))

    assert len(first) == 1
    assert len(second) == 0
    assert len(third) == 1


def test_global_interval_blocks_non_urgent_but_not_urgent():
    labels = ["person"]
    clock = _Clock()
    guide = YoloTTSGuide(
        config=YoloTTSConfig(
            min_score=0.1,
            min_global_interval_s=2.0,
            per_object_cooldown_s=0.0,
            max_messages_per_update=1,
        ),
        now_fn=clock.now,
    )

    # Large box -> "very close" -> priority 0 (urgent), should bypass global interval.
    urgent_det = _det(boxes=[[10, 10, 95, 95]], classes=[0], scores=[0.95])
    a1 = guide.build_alerts_from_hailo(urgent_det, labels, frame_shape=(100, 100))
    a2 = guide.build_alerts_from_hailo(urgent_det, labels, frame_shape=(100, 100))
    assert len(a1) == 1
    assert len(a2) == 1
    assert a1[0].priority == 0
    assert a2[0].priority == 0

    # Small box -> non-urgent and should be throttled globally.
    non_urgent_det = _det(boxes=[[10, 10, 30, 30]], classes=[0], scores=[0.95])
    b1 = guide.build_alerts_from_hailo(non_urgent_det, labels, frame_shape=(100, 100))
    b2 = guide.build_alerts_from_hailo(non_urgent_det, labels, frame_shape=(100, 100))
    assert len(b1) == 0
    assert len(b2) == 0
    clock.step(2.1)
    b3 = guide.build_alerts_from_hailo(non_urgent_det, labels, frame_shape=(100, 100))
    assert len(b3) == 1


def test_depth_map_drives_hint_and_priority():
    labels = ["person"]
    guide = YoloTTSGuide(config=YoloTTSConfig(min_score=0.1))
    depth = [[1.0 for _ in range(100)] for _ in range(100)]
    for y in range(20, 80):
        for x in range(10, 40):
            depth[y][x] = 0.05  # near region if near_is_small=True
    detections = _det(boxes=[[20, 10, 80, 40]], classes=[0], scores=[0.9])  # yxyx

    alerts = guide.build_alerts_from_hailo(detections, labels, depth_map=depth, frame_shape=(100, 100))
    assert len(alerts) == 1
    assert alerts[0].depth_hint == "very close"
    assert alerts[0].priority == 0


def test_speak_from_hailo_dispatches_to_speaker():
    labels = ["chair"]
    speaker = _FakeSpeaker()
    guide = YoloTTSGuide(
        speak_fn=speaker.speak,
        config=YoloTTSConfig(min_score=0.1, min_global_interval_s=0.0, per_object_cooldown_s=0.0),
    )
    detections = _det(boxes=[[20, 40, 80, 60]], classes=[0], scores=[0.9])

    alerts = guide.speak_from_hailo(detections, labels, frame_shape=(100, 100))
    assert len(alerts) == 1
    assert len(speaker.calls) == 1
    assert "chair" in speaker.calls[0][0]
