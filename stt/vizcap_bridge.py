from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class VizCapBridgeConfig:
    hef_path: Path
    fallback_mode: str = "safe"
    use_yolo: bool = True
    use_ocr: bool = False
    template_file: Path | None = None


def _load_module_from_path(module_path: Path):
    spec = importlib.util.spec_from_file_location("privasee_vizcap_module", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load VizCap module from: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class VizCapBridge:
    def __init__(self, config: VizCapBridgeConfig, module_path: Path | None = None) -> None:
        self.config = config
        project_root = Path(__file__).resolve().parent.parent
        vizcap_module_path = module_path or (
            project_root / "vision" / "tools" / "vizwiz_optimized_caption.py"
        )
        self._module = _load_module_from_path(vizcap_module_path)

        if config.template_file is not None:
            template = self._module.sanitize_template(config.template_file.read_text(encoding="utf-8"))
        else:
            template = self._module.DEFAULT_TEMPLATE

        self._captioner = self._module.VizWizOptimizedCaptioner(
            hef_path=config.hef_path,
            template=template,
            fallback_mode=config.fallback_mode,
            use_yolo=config.use_yolo,
            use_ocr=config.use_ocr,
        )

    def close(self) -> None:
        self._captioner.close()

    @staticmethod
    def _normalize_hint(transcript_hint: str | None) -> str:
        return " ".join((transcript_hint or "").strip().split())

    def caption_frame(
        self,
        frame_rgb: np.ndarray,
        transcript_hint: str | None = None,
        *,
        use_yolo: bool | None = None,
        use_ocr: bool | None = None,
    ) -> dict[str, Any]:
        hint = self._normalize_hint(transcript_hint)
        result = self._captioner.caption_frame(
            frame_rgb,
            transcript_hint=hint,
            use_yolo=use_yolo,
            use_ocr=use_ocr,
        )
        return {
            "caption": result.caption,
            "raw_caption": result.raw_caption,
            "latency_ms": result.latency_ms,
            "fallback_applied": bool(result.fallback_applied),
            "fallback_candidate": result.fallback_candidate,
            "meta_prefix_caught": bool(result.meta_prefix_caught),
            "request_hint": hint,
            "prompt": result.prompt,
            "yolo_labels": result.yolo_labels,
            "ocr_text": result.ocr_text,
        }

    def caption_image(self, image_path: Path, transcript_hint: str | None = None) -> dict[str, Any]:
        path = image_path.expanduser().resolve()
        hint = self._normalize_hint(transcript_hint)
        result = self._captioner.caption_image_path(path, transcript_hint=hint)

        return {
            "caption": result.caption,
            "raw_caption": result.raw_caption,
            "latency_ms": result.latency_ms,
            "fallback_applied": bool(result.fallback_applied),
            "fallback_candidate": result.fallback_candidate,
            "meta_prefix_caught": bool(result.meta_prefix_caught),
            "request_hint": hint,
            "prompt": result.prompt,
            "yolo_labels": result.yolo_labels,
            "ocr_text": result.ocr_text,
        }
