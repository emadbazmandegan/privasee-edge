from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from pipeline.smart_path import SmartPath, SmartPathConfig


def _write_test_image(path: Path) -> None:
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[:, :120] = (20, 40, 200)
    img[:, 120:220] = (200, 200, 40)
    img[:, 220:] = (40, 180, 120)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def test_smart_path_simulate_with_image_media(tmp_path):
    image_path = tmp_path / "scene_test.png"
    _write_test_image(image_path)

    smart = SmartPath(config=SmartPathConfig(simulate=True, media_path=image_path))
    text = smart.describe_scene()

    assert "Simulation scene summary" in text
    assert "frame size" in text
    smart.close()


def test_smart_path_hardware_mocked_models(tmp_path):
    image_path = tmp_path / "person_scene.png"
    _write_test_image(image_path)

    hef_dir = tmp_path / "hef"
    hef_dir.mkdir(parents=True)
    for name in ("yolov11n.hef", "qwen2_vl_2b_instruct.hef", "ocr_det.hef", "ocr.hef"):
        (hef_dir / name).touch()

    instances: dict[str, object] = {}

    class _FakeYolo:
        def __init__(self) -> None:
            self.closed = False

        def infer(self, _frame):
            return {
                "detection_boxes": [[0.2, 0.1, 0.9, 0.7]],  # yxyx
                "detection_classes": [0],  # person
                "detection_scores": [0.96],
                "num_detections": 1,
            }

        def close(self) -> None:
            self.closed = True

    class _FakeVLM:
        def __init__(self) -> None:
            self.closed = False

        def describe(self, _frame):
            return "Mock VLM description."

        def close(self) -> None:
            self.closed = True

    class _FakeOCR:
        def __init__(self) -> None:
            self.closed = False

        def read(self, _frame):
            return "I can read: TEST SIGN"

        def close(self) -> None:
            self.closed = True

    def device_factory():
        return object()

    def yolo_factory(_device, _hef_path):
        model = _FakeYolo()
        instances["yolo"] = model
        return model

    def vlm_factory(_device, _hef_path):
        model = _FakeVLM()
        instances["vlm"] = model
        return model

    def ocr_factory(_device, _det_hef, _rec_hef):
        model = _FakeOCR()
        instances["ocr"] = model
        return model

    smart = SmartPath(
        config=SmartPathConfig(simulate=False, hef_dir=hef_dir, media_path=image_path),
        device_factory=device_factory,
        yolo_factory=yolo_factory,
        vlm_factory=vlm_factory,
        ocr_factory=ocr_factory,
    )

    assert smart.validate_assets() == []
    assert "Mock VLM description." == smart.describe_scene()
    find_result = smart.find_object("person")
    assert "person is" in find_result
    assert "score" in find_result
    count_result = smart.count_people()
    assert "I see 1 people right now." in count_result
    clear_result = smart.is_path_clear()
    assert "not empty to walk" in clear_result
    assert "TEST SIGN" in smart.read_text()

    smart.close()
    assert instances["yolo"].closed is True
    assert instances["vlm"].closed is True
    assert instances["ocr"].closed is True


def test_smart_path_enroll_and_identify_person(tmp_path):
    image_path = tmp_path / "person_frame.jpg"
    _write_test_image(image_path)

    hef_dir = tmp_path / "hef"
    hef_dir.mkdir(parents=True)
    (hef_dir / "yolov11n.hef").touch()

    faces_dir = tmp_path / "faces"
    faces_dir.mkdir(parents=True)

    class _FakeYolo:
        def infer(self, _frame):
            return {
                "detection_boxes": [[0.25, 0.2, 0.95, 0.85]],  # yxyx
                "detection_classes": [0],  # person
                "detection_scores": [0.93],
                "num_detections": 1,
            }

        def close(self) -> None:
            pass

    smart = SmartPath(
        config=SmartPathConfig(
            simulate=False,
            hef_dir=hef_dir,
            faces_dir=faces_dir,
            media_path=image_path,
        ),
        device_factory=lambda: object(),
        yolo_factory=lambda _device, _hef: _FakeYolo(),
    )

    enroll_text = smart.enroll_person("Alice")
    assert "Enrolled Alice" in enroll_text

    identify_text = smart.identify_person()
    assert "Alice is" in identify_text
    smart.close()


# ---------------------------------------------------------------------------
# Context enrichment tests
# ---------------------------------------------------------------------------


def test_format_yolo_context_dedup_and_direction():
    """Deduplicates by label, maps 'ahead' -> 'center', respects max_objects."""
    detections = [
        {"label": "person", "score": 0.95, "direction": "ahead"},
        {"label": "person", "score": 0.80, "direction": "left"},
        {"label": "chair", "score": 0.70, "direction": "left"},
        {"label": "laptop", "score": 0.60, "direction": "right"},
        {"label": "cup", "score": 0.50, "direction": "ahead"},
        {"label": "book", "score": 0.40, "direction": "right"},
        {"label": "phone", "score": 0.30, "direction": "left"},
    ]
    result = SmartPath._format_yolo_context(detections, max_objects=5)
    # person should win with 0.95 (dedup keeps highest), direction "ahead" -> "center"
    assert "person (center)" in result
    assert "chair (left)" in result
    assert "laptop (right)" in result
    assert "cup (center)" in result
    assert "book (right)" in result
    # phone should be excluded (6th unique label, max_objects=5)
    assert "phone" not in result


def test_format_yolo_context_empty():
    assert SmartPath._format_yolo_context([]) == ""


def test_format_yolo_context_max_objects():
    detections = [{"label": f"obj{i}", "score": 0.9 - i * 0.1, "direction": "ahead"} for i in range(10)]
    result = SmartPath._format_yolo_context(detections, max_objects=3)
    parts = result.split(", ")
    assert len(parts) == 3


def test_qa_build_prompts_v5_with_context():
    context = "[Context hints - not guaranteed accurate]\nObjects detected: person (center)"
    prompts = SmartPath._qa_build_prompts_v5("What color is the shirt?", "open", context_block=context)
    assert len(prompts) == 1
    assert prompts[0].startswith("[Context hints")
    assert "Objects detected: person (center)" in prompts[0]
    assert "Answer in 1 to 3 words." in prompts[0]
    assert "Question: What color is the shirt?" in prompts[0]


def test_qa_build_prompts_v5_without_context():
    prompts = SmartPath._qa_build_prompts_v5("Is this a dog?", "open")
    assert len(prompts) == 1
    assert not prompts[0].startswith("[Context")
    assert "Answer in 1 to 3 words." in prompts[0]
    assert "Question: Is this a dog?" in prompts[0]


def test_extract_ocr_context_strips_prefix():
    """OCR pipeline prefix 'I can read: ' is stripped."""
    smart = SmartPath(config=SmartPathConfig(simulate=True))

    class _MockOCR:
        def read(self, _frame):
            return "I can read: Hello World"

        def close(self):
            pass

    smart._ocr_pipeline = _MockOCR()
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = smart._extract_ocr_context(dummy_frame)
    assert result == "Hello World"
    smart.close()


def test_extract_ocr_context_filters_sentinels():
    """Sentinel messages like 'cannot read' return empty."""
    smart = SmartPath(config=SmartPathConfig(simulate=True))

    class _MockOCR:
        def read(self, _frame):
            return "I cannot read any text"

        def close(self):
            pass

    smart._ocr_pipeline = _MockOCR()
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = smart._extract_ocr_context(dummy_frame)
    assert result == ""
    smart.close()


def test_extract_ocr_context_truncates():
    """Output truncated to max_chars."""
    smart = SmartPath(config=SmartPathConfig(simulate=True))

    class _MockOCR:
        def read(self, _frame):
            return "I can read: " + "A" * 200

        def close(self):
            pass

    smart._ocr_pipeline = _MockOCR()
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = smart._extract_ocr_context(dummy_frame, max_chars=20)
    assert len(result) == 20
    smart.close()


def test_extract_ocr_context_no_pipeline():
    """Returns empty when no OCR pipeline available."""
    smart = SmartPath(config=SmartPathConfig(simulate=True))
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = smart._extract_ocr_context(dummy_frame)
    assert result == ""
    smart.close()
