"""Verified model loading, prediction, and Grad-CAM for FruitDiseaseNet.

The saved model owns its rescaling and dataset-standardization layers. Inputs
to this module intentionally remain float32 RGB values in the 0 to 255 range.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, BinaryIO

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras


ImageSource = str | Path | Image.Image | BinaryIO


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file hash without loading the whole model into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FruitDiseasePredictor:
    """Thread-safe inference wrapper for the complete Keras checkpoint."""

    def __init__(
        self,
        model_path: str | Path,
        class_names_path: str | Path,
        class_details_path: str | Path,
        manifest_path: str | Path,
        app_config_path: str | Path,
        verify_hash: bool = True,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.class_names_path = Path(class_names_path).expanduser().resolve()
        self.class_details_path = Path(class_details_path).expanduser().resolve()
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.app_config_path = Path(app_config_path).expanduser().resolve()
        self._inference_lock = threading.RLock()
        self._gradient_model: keras.Model | None = None

        for required_path in (
            self.model_path,
            self.class_names_path,
            self.class_details_path,
            self.manifest_path,
            self.app_config_path,
        ):
            if not required_path.is_file():
                raise FileNotFoundError(f"Required file was not found: {required_path}")

        self.class_names: list[str] = json.loads(
            self.class_names_path.read_text(encoding="utf-8")
        )
        self.class_details: dict[str, dict[str, str]] = json.loads(
            self.class_details_path.read_text(encoding="utf-8")
        )
        self.manifest: dict[str, Any] = json.loads(
            self.manifest_path.read_text(encoding="utf-8")
        )
        self.config: dict[str, Any] = json.loads(
            self.app_config_path.read_text(encoding="utf-8")
        )

        expected_hash = str(self.manifest["sha256"]).lower()
        self.model_sha256 = sha256_file(self.model_path)
        if verify_hash and self.model_sha256 != expected_hash:
            raise ValueError(
                "Model integrity check failed. Expected SHA-256 "
                f"{expected_hash}, found {self.model_sha256}."
            )

        image_size = self.config.get("image_size", [224, 224])
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.last_feature_layer = str(
            self.config.get("last_feature_layer", "stage4_block2_out")
        )
        self.review_threshold = float(
            self.config.get("review_threshold", 0.80)
        )
        self.ambiguous_pairs = {
            frozenset(str(item) for item in pair)
            for pair in self.config.get("ambiguous_pairs", [])
            if len(pair) == 2
        }

        # This is a complete model archive, not a weights-only checkpoint.
        self.model = keras.models.load_model(
            self.model_path,
            compile=False,
            safe_mode=True,
        )
        self._validate_loaded_model()

    def _validate_loaded_model(self) -> None:
        """Fail early if the checkpoint and deployment contract disagree."""

        expected_name = str(self.manifest.get("model_name", "FruitDiseaseNet"))
        if self.model.name != expected_name:
            raise ValueError(
                f"Expected model name {expected_name!r}, found {self.model.name!r}."
            )

        input_shape = tuple(self.model.input_shape)
        expected_input = (None, *self.image_size, 3)
        if input_shape != expected_input:
            raise ValueError(
                f"Expected input shape {expected_input}, found {input_shape}."
            )

        output_count = int(self.model.output_shape[-1])
        if output_count != len(self.class_names):
            raise ValueError(
                "Class mapping does not match model output: "
                f"{len(self.class_names)} names for {output_count} outputs."
            )

        expected_count = int(self.manifest.get("output_classes", output_count))
        if output_count != expected_count:
            raise ValueError(
                f"Expected {expected_count} model outputs, found {output_count}."
            )

        required_layers = set(self.manifest.get("required_layers", []))
        available_layers = {layer.name for layer in self.model.layers}
        missing_layers = sorted(required_layers - available_layers)
        if missing_layers:
            raise ValueError(
                "The model is missing required deployment layers: "
                + ", ".join(missing_layers)
            )

    @staticmethod
    def open_image(source: ImageSource) -> Image.Image:
        """Open an image safely, apply EXIF rotation, and return RGB pixels."""

        if isinstance(source, Image.Image):
            image = source.copy()
        else:
            image = Image.open(source)
        return ImageOps.exif_transpose(image).convert("RGB")

    def prepare_image(
        self,
        source: ImageSource,
    ) -> tuple[Image.Image, np.ndarray]:
        """Return the display image and raw 0 to 255 model batch."""

        original = self.open_image(source)
        height, width = self.image_size
        resized = original.resize((width, height), Image.Resampling.LANCZOS)
        array = np.asarray(resized, dtype=np.float32)
        return original, np.expand_dims(array, axis=0)

    def _details_for(self, class_name: str) -> dict[str, str]:
        details = self.class_details.get(class_name, {})
        return {
            "display_name": str(details.get("display_name", class_name)),
            "fruit": str(details.get("fruit", "Unknown fruit")),
            "condition": str(details.get("condition", class_name)),
            "category": str(details.get("category", "Unknown")),
        }

    def _format_prediction(
        self,
        probabilities: np.ndarray,
        top_k: int,
    ) -> dict[str, Any]:
        probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        if probabilities.size != len(self.class_names):
            raise RuntimeError(
                f"Model returned {probabilities.size} values, expected "
                f"{len(self.class_names)}."
            )
        if not np.all(np.isfinite(probabilities)):
            raise RuntimeError("Model returned non-finite probabilities.")

        top_k = max(1, min(int(top_k), len(self.class_names)))
        indices = np.argsort(probabilities)[::-1][:top_k]
        top_predictions: list[dict[str, Any]] = []
        for rank, raw_index in enumerate(indices, start=1):
            index = int(raw_index)
            class_name = self.class_names[index]
            details = self._details_for(class_name)
            top_predictions.append(
                {
                    "rank": rank,
                    "class_index": index,
                    "class_name": class_name,
                    **details,
                    "probability": float(probabilities[index]),
                }
            )

        best = top_predictions[0]
        second_probability = (
            float(top_predictions[1]["probability"])
            if len(top_predictions) > 1
            else 0.0
        )
        review_reasons: list[str] = []
        if float(best["probability"]) < self.review_threshold:
            review_reasons.append(
                f"Confidence is below the {self.review_threshold:.0%} review threshold."
            )

        if len(top_predictions) > 1:
            top_pair = frozenset(
                item["class_name"] for item in top_predictions[:2]
            )
            if top_pair in self.ambiguous_pairs:
                review_reasons.append(
                    "The top two results are the known bacterial-mango and "
                    "scab-mango confusion pair."
                )

        return {
            "predicted_index": int(best["class_index"]),
            "predicted_class": str(best["class_name"]),
            "display_name": str(best["display_name"]),
            "fruit": str(best["fruit"]),
            "condition": str(best["condition"]),
            "category": str(best["category"]),
            "confidence": float(best["probability"]),
            "confidence_margin": float(best["probability"] - second_probability),
            "needs_review": bool(review_reasons),
            "review_reasons": review_reasons,
            "top_predictions": top_predictions,
        }

    def predict(self, source: ImageSource, top_k: int = 3) -> dict[str, Any]:
        """Run one thread-safe prediction."""

        _, batch = self.prepare_image(source)
        with self._inference_lock:
            tensor = self.model(batch, training=False)
            probabilities = np.asarray(tensor)[0]
        return self._format_prediction(probabilities, top_k)

    def predict_rgb_array(
        self,
        rgb_array: np.ndarray,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Predict a uint8 RGB webcam frame."""

        array = np.asarray(rgb_array)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("Expected a height x width x 3 RGB frame.")
        image = Image.fromarray(np.uint8(np.clip(array, 0, 255)), mode="RGB")
        return self.predict(image, top_k=top_k)

    def _get_gradient_model(self) -> keras.Model:
        if self._gradient_model is None:
            feature_layer = self.model.get_layer(self.last_feature_layer)
            self._gradient_model = keras.Model(
                inputs=self.model.inputs,
                outputs=[feature_layer.output, self.model.output],
                name="fruitdiseasenet_gradcam",
            )
        return self._gradient_model

    def gradcam(
        self,
        source: ImageSource,
        class_index: int | None = None,
    ) -> tuple[Image.Image, np.ndarray, int]:
        """Return original image, normalized heatmap, and explained class."""

        original, batch = self.prepare_image(source)
        with self._inference_lock:
            gradient_model = self._get_gradient_model()
            with tf.GradientTape() as tape:
                feature_maps, predictions = gradient_model([batch], training=False)
                selected_index = (
                    int(tf.argmax(predictions[0]).numpy())
                    if class_index is None
                    else int(class_index)
                )
                class_score = predictions[:, selected_index]

            gradients = tape.gradient(class_score, feature_maps)
            if gradients is None:
                raise RuntimeError("Grad-CAM gradients could not be calculated.")
            feature_maps = tf.cast(feature_maps, tf.float32)
            gradients = tf.cast(gradients, tf.float32)
            weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
            heatmap = tf.reduce_sum(feature_maps[0] * weights, axis=-1)
            heatmap = tf.maximum(heatmap, 0)
            maximum = tf.reduce_max(heatmap)
            heatmap = tf.where(maximum > 0, heatmap / maximum, heatmap)
            heatmap_array = heatmap.numpy()

        return original, heatmap_array, selected_index

    @staticmethod
    def create_gradcam_overlay(
        original: Image.Image,
        heatmap: np.ndarray,
        alpha: float = 0.42,
    ) -> Image.Image:
        """Blend a dependency-light jet-style heatmap with an RGB image."""

        if not 0.0 <= alpha <= 1.0:
            raise ValueError("Grad-CAM alpha must be between 0 and 1.")
        gray = Image.fromarray(
            np.uint8(np.clip(heatmap, 0, 1) * 255),
            mode="L",
        ).resize(original.size, Image.Resampling.BILINEAR)
        values = np.asarray(gray, dtype=np.float32) / 255.0
        red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
        green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
        blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
        colors = np.stack([red, green, blue], axis=-1) * 255.0
        original_array = np.asarray(original, dtype=np.float32)
        overlay = np.clip(
            (1.0 - alpha) * original_array + alpha * colors,
            0,
            255,
        ).astype(np.uint8)
        return Image.fromarray(overlay, mode="RGB")

    def model_summary(self) -> dict[str, Any]:
        """Return small verified facts suitable for the app status panel."""

        return {
            "name": self.model.name,
            "input_shape": list(self.model.input_shape),
            "output_shape": list(self.model.output_shape),
            "classes": len(self.class_names),
            "layers": len(self.model.layers),
            "sha256": self.model_sha256,
            "keras_saved_version": self.manifest.get("keras_saved_version"),
        }
