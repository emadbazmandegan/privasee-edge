from __future__ import annotations

from apps.runtime.main import build_config, build_parser


def test_runtime_main_vizcap_defaults_disable_yolo_and_ocr():
    parser = build_parser()
    args = parser.parse_args(["headless", "--runtime-mode", "vizcap"])
    cfg = build_config(args)
    assert cfg.vlm.vizcap_use_yolo is False
    assert cfg.vlm.vizcap_use_ocr is False


def test_runtime_main_vizcap_flags_enable_options():
    parser = build_parser()
    args = parser.parse_args(
        ["headless", "--runtime-mode", "vizcap", "--vizcap-use-yolo", "--vizcap-use-ocr"]
    )
    cfg = build_config(args)
    assert cfg.vlm.vizcap_use_yolo is True
    assert cfg.vlm.vizcap_use_ocr is True
