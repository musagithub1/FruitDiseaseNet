"""End-to-end installation and model contract check."""

from __future__ import annotations

import platform
import tempfile
from pathlib import Path

import streamlit
import streamlit_webrtc

# Import the WebRTC stack before TensorFlow. In some Linux environments both
# libraries load native multimedia dependencies, and this order avoids a native
# library collision during process startup.
import av
import keras
import numpy as np
import tensorflow as tf
from PIL import Image

from src.inference import FruitDiseasePredictor
from src.settings import (
    APP_CONFIG_PATH,
    CLASS_DETAILS_PATH,
    CLASS_NAMES_PATH,
    MODEL_MANIFEST_PATH,
    model_path,
)
from src.storage import StorageManager


def main() -> int:
    print("FruitDiseaseNet deployment check")
    print("=" * 48)
    print("Operating system:", platform.platform())
    print("Python:", platform.python_version())
    print("TensorFlow:", tf.__version__)
    print("Keras:", keras.__version__)
    print("Streamlit:", streamlit.__version__)
    print("streamlit-webrtc:", streamlit_webrtc.__version__)
    print("PyAV:", av.__version__)
    print("GPU devices:", tf.config.list_physical_devices("GPU"))

    try:
        predictor = FruitDiseasePredictor(
            model_path=model_path(),
            class_names_path=CLASS_NAMES_PATH,
            class_details_path=CLASS_DETAILS_PATH,
            manifest_path=MODEL_MANIFEST_PATH,
            app_config_path=APP_CONFIG_PATH,
            verify_hash=True,
        )

        height, width = predictor.image_size
        x = np.linspace(0, 255, width, dtype=np.uint8)
        y = np.linspace(255, 0, height, dtype=np.uint8)
        red = np.tile(x, (height, 1))
        green = np.tile(y[:, None], (1, width))
        blue = np.full((height, width), 96, dtype=np.uint8)
        synthetic = Image.fromarray(np.stack([red, green, blue], axis=-1), mode="RGB")

        result = predictor.predict(synthetic, top_k=3)
        _, batch = predictor.prepare_image(synthetic)
        probabilities = np.asarray(predictor.model(batch, training=False))[0]
        if probabilities.shape != (14,):
            raise RuntimeError(f"Unexpected probability shape: {probabilities.shape}")
        if not np.all(np.isfinite(probabilities)):
            raise RuntimeError("Synthetic prediction contains non-finite values.")
        if not np.isclose(float(probabilities.sum()), 1.0, atol=1e-4):
            raise RuntimeError(
                f"Softmax probabilities sum to {float(probabilities.sum()):.8f}."
            )

        original, heatmap, _ = predictor.gradcam(
            synthetic,
            class_index=result["predicted_index"],
        )
        overlay = predictor.create_gradcam_overlay(original, heatmap)
        if overlay.size != synthetic.size:
            raise RuntimeError("Grad-CAM overlay size does not match the input.")

        with tempfile.TemporaryDirectory(prefix="fruitdiseasenet-check-") as temp:
            storage = StorageManager(Path(temp), "setup_check")
            storage.save_event(
                image=synthetic,
                result=result,
                source="setup_check",
                original_name="synthetic.jpg",
                gradcam_overlay=overlay,
            )
            archive = storage.session_zip()
            if len(archive) < 100:
                raise RuntimeError("Saved-session ZIP was unexpectedly small.")

    except Exception as error:
        print("\nSETUP CHECK FAILED")
        print(type(error).__name__ + ":", error)
        return 1

    summary = predictor.model_summary()
    print("\nModel:", predictor.model_path)
    print("Model name:", summary["name"])
    print("Model SHA-256:", summary["sha256"])
    print("Input shape:", summary["input_shape"])
    print("Output shape:", summary["output_shape"])
    print("Layers:", summary["layers"])
    print("Synthetic top prediction:", result["display_name"])
    print("Synthetic probability sum:", f"{float(probabilities.sum()):.8f}")
    print("Grad-CAM shape:", tuple(heatmap.shape))
    print("Storage round trip: passed")
    print("\nSETUP CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
