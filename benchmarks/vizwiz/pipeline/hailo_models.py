"""
Hailo NPU model wrappers for Vision Assist.

All models share a single VDevice with ROUND_ROBIN scheduling.
Each wrapper handles preprocessing, inference, and postprocessing for its model.

Hardware imports (hailo_platform) are deferred so the module can be imported
in simulation/test environments without the Hailo SDK installed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from orchestration.pipeline.yolo_postprocess import parse_nms_output

log = logging.getLogger(__name__)


# Policy A: base QA prompt used when YOLO and OCR are off.
def _prompt_base(*, force_answer: bool) -> str:
    base = "Answer the blind user's question from the image. Be brief."
    if not force_answer:
        base += " If unsure, say 'not sure.'"
    return base


def _policy_prompt(*, qa_policy: str, force_answer: bool) -> str:
    prompt = _prompt_base(force_answer=force_answer)
    qa_policy = str(qa_policy or "A").strip().upper()
    if qa_policy == "B":
        return prompt + " Use the provided objects only if relevant."
    if qa_policy == "C":
        return prompt + " Use the provided text only if relevant."
    if qa_policy == "D":
        return prompt + " Use the provided retrieval cues only if relevant."
    return prompt


def _apply_preprocessing(
    frame_rgb: np.ndarray,
    clahe_clip_limit: float = 2.0,
    sharpen_strength: float = 0.3,
) -> np.ndarray:
    """Apply CLAHE + unsharp mask to enhance image quality.

    Designed for VizWiz images taken by blind users — often blurry,
    dark, or low-contrast.
    """
    # CLAHE on L channel in LAB color space (preserves color)
    lab = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # Unsharp mask sharpening
    if sharpen_strength > 0:
        blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=3)
        enhanced = cv2.addWeighted(enhanced, 1.0 + sharpen_strength, blurred, -sharpen_strength, 0)
        enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)

    return enhanced


class SharedHailoDevice:
    """Shared VDevice for all Hailo models with ROUND_ROBIN scheduling."""

    def __init__(self) -> None:
        from hailo_platform import HailoSchedulingAlgorithm, VDevice

        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        params.group_id = "SHARED"
        self.vdevice = VDevice(params)
        log.info("SharedHailoDevice created (ROUND_ROBIN, group=SHARED)")


class _BaseModel:
    """Base class for HailoRT inference models."""

    def __init__(
        self, device: SharedHailoDevice, hef_path: str | Path, output_type: str = "FLOAT32"
    ) -> None:
        from hailo_platform import FormatType

        self._hef_path = str(hef_path)
        self._infer_model = device.vdevice.create_infer_model(self._hef_path)
        self._infer_model.set_batch_size(1)

        # Set output format
        for output in self._infer_model.outputs:
            output.set_format_type(getattr(FormatType, output_type))

        self._configured_ctx = self._infer_model.configure()
        self._configured = self._configured_ctx.__enter__()

        # Cache input/output info
        from hailo_platform import HEF

        hef = HEF(self._hef_path)
        input_info = hef.get_input_vstream_infos()[0]
        self._input_shape = tuple(input_info.shape)
        # Hailo HEFs can expose either HWC (H, W, C) or NHWC (N, H, W, C).
        if len(self._input_shape) == 4:
            self._input_h = int(self._input_shape[1])
            self._input_w = int(self._input_shape[2])
        elif len(self._input_shape) == 3:
            self._input_h = int(self._input_shape[0])
            self._input_w = int(self._input_shape[1])
        else:
            raise ValueError(
                f"Unsupported input tensor shape for {Path(hef_path).name}: {self._input_shape}"
            )

        self._output_names = [o.name for o in self._infer_model.outputs]
        self._output_shapes = {o.name: tuple(o.shape) for o in self._infer_model.outputs}

        log.info(
            "Loaded %s: input=%dx%d outputs=%s",
            Path(hef_path).name,
            self._input_w,
            self._input_h,
            self._output_names,
        )

    def _run_inference(self, input_frame: np.ndarray) -> dict[str, np.ndarray]:
        """Run synchronous inference. Returns dict of output_name -> numpy array."""
        output_buffers = {
            name: np.empty(self._output_shapes[name], dtype=np.float32) for name in self._output_names
        }
        bindings = self._configured.create_bindings(output_buffers=output_buffers)
        bindings.input().set_buffer(input_frame)
        self._configured.wait_for_async_ready(timeout_ms=10000)
        job = self._configured.run_async([bindings], lambda *a, **kw: None)
        job.wait(10000)
        return output_buffers

    def close(self) -> None:
        if hasattr(self, "_configured_ctx") and self._configured_ctx is not None:
            self._configured_ctx.__exit__(None, None, None)
            self._configured_ctx = None


class YoloV11nModel(_BaseModel):
    """yolov11n object detection on Hailo-10H NPU."""

    def __init__(
        self, device: SharedHailoDevice, hef_path: str | Path, score_threshold: float = 0.38
    ) -> None:
        super().__init__(device, hef_path, output_type="FLOAT32")
        self._score_threshold = score_threshold

    def infer(self, frame_rgb: np.ndarray) -> dict[str, Any]:
        """Run detection on an RGB frame.

        Returns dict with detection_boxes (yxyx), detection_classes, detection_scores, num_detections.
        """
        resized = cv2.resize(frame_rgb, (self._input_w, self._input_h))
        input_data = np.expand_dims(resized.astype(np.uint8), axis=0)

        outputs = self._run_inference(input_data)

        # NMS output is the first (and typically only) output tensor
        nms_buffer = list(outputs.values())[0]
        return parse_nms_output(nms_buffer, num_classes=80, score_threshold=self._score_threshold)


class SCDepthV3Model(_BaseModel):
    """scdepthv3 monocular depth estimation on Hailo-10H NPU."""

    def __init__(self, device: SharedHailoDevice, hef_path: str | Path) -> None:
        super().__init__(device, hef_path, output_type="FLOAT32")

    def infer(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Run depth estimation on an RGB frame.

        Returns 2D float32 depth map of shape (depth_h, depth_w).
        """
        resized = cv2.resize(frame_rgb, (self._input_w, self._input_h))
        input_data = np.expand_dims(resized.astype(np.uint8), axis=0)

        outputs = self._run_inference(input_data)

        depth_raw = list(outputs.values())[0]
        # Squeeze batch and channel dims → 2D
        depth_2d = np.squeeze(depth_raw).astype(np.float32)
        if depth_2d.ndim != 2:
            # If still 3D (H,W,1), take first channel
            depth_2d = depth_2d[:, :, 0] if depth_2d.shape[-1] == 1 else depth_2d[0]
        return depth_2d


class Qwen2VLModel:
    """Qwen2-VL-2B-Instruct vision language model on Hailo-10H NPU."""

    def __init__(self, device: SharedHailoDevice, hef_path: str | Path) -> None:
        from hailo_platform.genai import VLM

        self._vlm = VLM(device.vdevice, str(hef_path))
        log.info("Loaded Qwen2-VL-2B from %s", Path(hef_path).name)

    @staticmethod
    def _prepare_frame(
        frame_rgb: np.ndarray,
        enable_preprocessing: bool = False,
        clahe_clip_limit: float = 2.0,
        sharpen_strength: float = 0.3,
    ) -> np.ndarray:
        frame = np.asarray(frame_rgb, dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected RGB frame of shape (H, W, 3), got {frame.shape}")

        if enable_preprocessing:
            frame = _apply_preprocessing(frame, clahe_clip_limit, sharpen_strength)

        # Hailo VLM sample expects 336x336 RGB uint8 input.
        return cv2.resize(frame, (336, 336), interpolation=cv2.INTER_LINEAR).astype(np.uint8)

    @staticmethod
    def _clean_response(text: str) -> str:
        cleaned = str(text).replace("<|im_end|>", "").strip()
        if ". [{'type'" in cleaned:
            cleaned = cleaned.split(". [{'type'", 1)[0].strip()
        return cleaned

    def describe(
        self,
        frame_rgb: np.ndarray,
        prompt: str = "Describe what you see in one or two sentences.",
        enable_preprocessing: bool = False,
        clahe_clip_limit: float = 2.0,
        sharpen_strength: float = 0.3,
    ) -> str:
        """Generate a scene description from an image frame."""
        image = self._prepare_frame(frame_rgb, enable_preprocessing, clahe_clip_limit, sharpen_strength)
        formatted = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are a concise visual assistant for blind navigation."},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        response = self._vlm.generate_all(
            prompt=formatted,
            frames=[image],
            temperature=0.1,
            seed=42,
            max_generated_tokens=150,
        )
        return self._clean_response(str(response))

    def ask(
        self,
        frame_rgb: np.ndarray,
        question: str,
        enable_preprocessing: bool = False,
        clahe_clip_limit: float = 2.0,
        sharpen_strength: float = 0.3,
        *,
        temperature: float = 0.1,
        seed: int = 42,
        max_generated_tokens: int = 100,
        qa_policy: str = "A",
        force_answer: bool = False,
        policy_context: dict[str, str] | None = None,
    ) -> str:
        """Ask a question about the current frame."""
        image = self._prepare_frame(frame_rgb, enable_preprocessing, clahe_clip_limit, sharpen_strength)
        qa_policy = str(qa_policy or "A").strip().upper()
        context = policy_context or {}
        system_prompt = _policy_prompt(qa_policy=qa_policy, force_answer=force_answer)
        if qa_policy == "B":
            user_parts = [system_prompt]
            objects_text = str(context.get("objects", "")).strip()
            if objects_text:
                user_parts.append(f"Objects: {objects_text}")
            user_parts.append(f"Question: {question}")
            user_text = "\n".join(user_parts)
        elif qa_policy == "C":
            user_parts = [system_prompt]
            ocr_text = str(context.get("text", "")).strip()
            if ocr_text:
                user_parts.append(f"Text: {ocr_text}")
            user_parts.append(f"Question: {question}")
            user_text = "\n".join(user_parts)
        elif qa_policy == "D":
            user_parts = [system_prompt]
            cues_text = str(context.get("cues", "")).strip()
            if cues_text:
                user_parts.append(f"Possible visual cues: {cues_text}")
            user_parts.append(f"Question: {question}")
            user_text = "\n".join(user_parts)
        else:
            user_text = f"{question}\n\n{system_prompt}"
        formatted = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": system_prompt},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        response = self._vlm.generate_all(
            prompt=formatted,
            frames=[image],
            temperature=float(temperature),
            seed=int(seed),
            max_generated_tokens=int(max_generated_tokens),
        )
        return self._clean_response(str(response))

    def close(self) -> None:
        try:
            self._vlm.clear_context()
        except Exception:
            pass
        try:
            self._vlm.release()
        except Exception:
            pass


class SigLIP2ImageEncoderModel(_BaseModel):
    """SigLIP2 image encoder on Hailo-10H for phrase-bank retrieval."""

    def __init__(self, device: SharedHailoDevice, hef_path: str | Path) -> None:
        super().__init__(device, hef_path, output_type="FLOAT32")

    def infer_embedding(
        self,
        frame_rgb: np.ndarray,
        enable_preprocessing: bool = False,
        clahe_clip_limit: float = 2.0,
        sharpen_strength: float = 0.3,
    ) -> np.ndarray:
        frame = np.asarray(frame_rgb, dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected RGB frame of shape (H, W, 3), got {frame.shape}")
        if enable_preprocessing:
            frame = _apply_preprocessing(frame, clahe_clip_limit, sharpen_strength)
        resized = cv2.resize(frame, (self._input_w, self._input_h), interpolation=cv2.INTER_LINEAR)
        input_data = np.expand_dims(resized.astype(np.uint8), axis=0)
        outputs = self._run_inference(input_data)
        vector = np.squeeze(list(outputs.values())[0]).astype(np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-8:
            return vector
        return vector / norm


class OCRPipeline:
    """Two-stage OCR: text detection (ocr_det) + text recognition (ocr)."""

    def __init__(
        self, device: SharedHailoDevice, det_hef_path: str | Path, rec_hef_path: str | Path
    ) -> None:
        self._det = _BaseModel(device, det_hef_path, output_type="FLOAT32")
        self._rec = _BaseModel(device, rec_hef_path, output_type="FLOAT32")
        log.info("OCR pipeline loaded: det=%s rec=%s", Path(det_hef_path).name, Path(rec_hef_path).name)

    def read(self, frame_rgb: np.ndarray) -> str:
        """Detect and read text in the frame. Returns concatenated text."""
        # Stage 1: detect text regions
        det_input = cv2.resize(frame_rgb, (self._det._input_w, self._det._input_h))
        det_input = np.expand_dims(det_input.astype(np.uint8), axis=0)
        det_outputs = self._det._run_inference(det_input)

        regions = self._parse_text_regions(det_outputs, frame_rgb.shape[:2])
        if not regions:
            return "I cannot read any text in the current view."

        # Stage 2: recognize text in each region
        texts: list[str] = []
        for x1, y1, x2, y2 in regions:
            crop = frame_rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            rec_input = cv2.resize(crop, (self._rec._input_w, self._rec._input_h))
            rec_input = np.expand_dims(rec_input.astype(np.uint8), axis=0)
            rec_outputs = self._rec._run_inference(rec_input)
            text = self._decode_text(rec_outputs)
            if text:
                texts.append(text)

        if not texts:
            return "I detected text regions but could not read them clearly."
        return "I can read: " + " ".join(texts)

    @staticmethod
    def _parse_text_regions(
        outputs: dict[str, np.ndarray], frame_shape: tuple[int, int]
    ) -> list[tuple[int, int, int, int]]:
        """Parse text detection output into bounding boxes in frame coordinates.

        This is a simplified parser — the exact format depends on the ocr_det HEF.
        Returns list of (x1, y1, x2, y2) in pixel coords.
        """
        fh, fw = frame_shape
        regions: list[tuple[int, int, int, int]] = []

        # The ocr_det model outputs a heatmap/segmentation map for text regions.
        # We threshold and find contours as bounding boxes.
        raw = list(outputs.values())[0]
        heatmap = np.squeeze(raw)
        if heatmap.ndim == 3:
            heatmap = heatmap.max(axis=-1)

        # Normalize to 0-255 for thresholding
        if heatmap.max() > 0:
            norm = ((heatmap - heatmap.min()) / (heatmap.max() - heatmap.min()) * 255).astype(np.uint8)
        else:
            return []

        _, binary = cv2.threshold(norm, 128, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        scale_x = fw / heatmap.shape[1]
        scale_y = fh / heatmap.shape[0]

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 3 or h < 3:
                continue
            x1 = max(0, int(x * scale_x))
            y1 = max(0, int(y * scale_y))
            x2 = min(fw, int((x + w) * scale_x))
            y2 = min(fh, int((y + h) * scale_y))
            regions.append((x1, y1, x2, y2))

        return regions

    @staticmethod
    def _decode_text(outputs: dict[str, np.ndarray]) -> str:
        """Decode text recognition model output to string.

        OCR recognition models typically output a sequence of character logits.
        We take argmax per position and decode to ASCII/printable chars.
        """
        raw = list(outputs.values())[0]
        logits = np.squeeze(raw)

        if logits.ndim == 1:
            return ""

        # logits shape: (seq_len, num_chars) — take argmax per timestep
        indices = np.argmax(logits, axis=-1)

        # CTC-style decoding: collapse repeats, remove blanks (index 0)
        chars: list[int] = []
        prev = -1
        for idx in indices:
            idx = int(idx)
            if idx != prev and idx != 0:
                chars.append(idx)
            prev = idx

        # Map indices to printable ASCII (common OCR charset: 0=blank, 1-10=digits, 11-36=A-Z, 37-62=a-z, 63+=punctuation)
        charset = " 0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
        text = ""
        for c in chars:
            if 0 < c < len(charset):
                text += charset[c]

        return text.strip()

    def close(self) -> None:
        self._det.close()
        self._rec.close()


class HailoSTT:
    """Whisper speech-to-text on Hailo-10H NPU."""

    def __init__(self, device: SharedHailoDevice, hef_path: str | Path) -> None:
        from hailo_platform.genai import Speech2Text

        self._s2t = Speech2Text(device.vdevice, str(hef_path))
        log.info("Loaded Whisper STT from %s", Path(hef_path).name)

    def transcribe(self, audio_data: np.ndarray, language: str = "en", timeout_ms: int = 15000) -> str:
        """Transcribe audio to text.

        Args:
            audio_data: float32 numpy array at 16kHz mono.
            language: Language code.
            timeout_ms: Maximum time to wait for transcription.
        """
        from hailo_platform.genai import Speech2TextTask

        segments = self._s2t.generate_all_segments(
            audio_data=audio_data,
            task=Speech2TextTask.TRANSCRIBE,
            language=language,
            timeout_ms=timeout_ms,
        )
        if not segments:
            return ""
        return "".join(seg.text for seg in segments).strip()
