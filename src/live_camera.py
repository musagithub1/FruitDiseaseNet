"""Continuous browser-camera inference for streamlit-webrtc."""

from __future__ import annotations

import threading
import time
from typing import Any

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .inference import FruitDiseasePredictor


class LiveInferenceState:
    """Stateful, thread-safe video callback and snapshot holder."""

    def __init__(
        self,
        predictor: FruitDiseasePredictor,
        process_every_n_frames: int = 6,
    ) -> None:
        self.predictor = predictor
        self._lock = threading.RLock()
        self._process_every_n_frames = max(1, int(process_every_n_frames))
        self._frame_number = 0
        self._last_result: dict[str, Any] | None = None
        self._last_predicted_rgb: np.ndarray | None = None
        self._last_inference_seconds: float | None = None
        self._last_error: str | None = None

    def set_interval(self, value: int) -> None:
        with self._lock:
            self._process_every_n_frames = max(1, int(value))

    @staticmethod
    def _font() -> ImageFont.ImageFont:
        try:
            return ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
        except OSError:
            return ImageFont.load_default()

    @classmethod
    def _annotate(
        cls,
        rgb: np.ndarray,
        result: dict[str, Any] | None,
        error: str | None,
    ) -> np.ndarray:
        image = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(image, mode="RGBA")
        font = cls._font()

        if error:
            lines = ["Inference error", error[:70]]
            color = (160, 24, 24, 225)
        elif result is None:
            lines = ["FruitDiseaseNet is warming up..."]
            color = (24, 75, 52, 225)
        else:
            lines = [
                f"{result['fruit']}: {result['condition']}",
                f"Confidence: {result['confidence']:.1%}",
            ]
            if result.get("needs_review"):
                lines.append("Manual review recommended")
                color = (172, 94, 0, 230)
            else:
                color = (14, 103, 69, 230)

        line_height = 27
        box_height = 20 + line_height * len(lines)
        box_width = min(image.width - 24, 520)
        draw.rounded_rectangle(
            (12, 12, 12 + box_width, 12 + box_height),
            radius=12,
            fill=color,
        )
        for index, line in enumerate(lines):
            draw.text(
                (26, 22 + index * line_height),
                line,
                font=font,
                fill=(255, 255, 255, 255),
            )
        return np.asarray(image, dtype=np.uint8)

    def process_frame(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Classify selected frames and annotate every outgoing frame."""

        bgr = frame.to_ndarray(format="bgr24")
        rgb = bgr[:, :, ::-1].copy()

        with self._lock:
            self._frame_number += 1
            interval = self._process_every_n_frames
            should_process = (
                self._last_result is None
                or self._frame_number % interval == 0
            )

        if should_process:
            started = time.perf_counter()
            try:
                result = self.predictor.predict_rgb_array(rgb, top_k=3)
                elapsed = time.perf_counter() - started
                with self._lock:
                    self._last_result = result
                    self._last_predicted_rgb = rgb.copy()
                    self._last_inference_seconds = elapsed
                    self._last_error = None
            except Exception as error:
                with self._lock:
                    self._last_error = str(error)

        with self._lock:
            result_copy = (
                dict(self._last_result) if self._last_result is not None else None
            )
            error_copy = self._last_error

        annotated_rgb = self._annotate(rgb, result_copy, error_copy)
        annotated_bgr = annotated_rgb[:, :, ::-1]
        return av.VideoFrame.from_ndarray(annotated_bgr, format="bgr24")

    def snapshot(self) -> tuple[Image.Image, dict[str, Any]] | None:
        """Return the most recently classified frame and its matching result."""

        with self._lock:
            if self._last_predicted_rgb is None or self._last_result is None:
                return None
            image = Image.fromarray(self._last_predicted_rgb.copy(), mode="RGB")
            result = dict(self._last_result)
            result["top_predictions"] = [
                dict(item) for item in self._last_result["top_predictions"]
            ]
            result["review_reasons"] = list(
                self._last_result.get("review_reasons", [])
            )
            return image, result

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "frames_seen": self._frame_number,
                "has_prediction": self._last_result is not None,
                "last_inference_seconds": self._last_inference_seconds,
                "last_error": self._last_error,
                "process_every_n_frames": self._process_every_n_frames,
            }
