"""FruitDiseaseNet Streamlit deployment application."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st


st.set_page_config(
    page_title="FruitDiseaseNet Studio",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

from PIL import Image
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from src.inference import FruitDiseasePredictor
from src.live_camera import LiveInferenceState
from src.settings import (
    APP_CONFIG,
    APP_CONFIG_PATH,
    CLASS_DETAILS_PATH,
    CLASS_NAMES_PATH,
    MODEL_MANIFEST_PATH,
    data_directory,
    load_json,
    model_path,
    rtc_configuration,
)
from src.storage import StorageManager


st.markdown(
    """
    <style>
      :root {
        --leaf: #147d57;
        --leaf-dark: #0c4f3a;
        --lime: #a8d96f;
        --cream: #f7faf5;
      }
      [data-testid="stAppViewContainer"] {
        background:
          radial-gradient(circle at 8% 4%, rgba(168,217,111,.14), transparent 28%),
          radial-gradient(circle at 94% 8%, rgba(20,125,87,.10), transparent 24%);
      }
      .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 22px;
        color: white;
        background: linear-gradient(118deg, #0b4c38 0%, #147d57 56%, #5c9d4b 100%);
        box-shadow: 0 14px 40px rgba(12,79,58,.18);
        margin-bottom: 1rem;
      }
      .hero h1 { margin: 0; font-size: clamp(2rem, 5vw, 3.25rem); }
      .hero p { margin: .45rem 0 0; opacity: .92; font-size: 1.05rem; }
      .soft-card {
        border: 1px solid rgba(20,125,87,.20);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        background: rgba(255,255,255,.66);
      }
      .eyebrow {
        text-transform: uppercase;
        letter-spacing: .13em;
        font-weight: 750;
        color: #147d57;
        font-size: .76rem;
      }
      [data-testid="stMetric"] {
        border: 1px solid rgba(20,125,87,.16);
        background: rgba(255,255,255,.70);
        padding: .75rem 1rem;
        border-radius: 15px;
      }
      .review-ok { color: #0f6949; font-weight: 700; }
      .footer-note { opacity: .72; font-size: .86rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Verifying and loading FruitDiseaseNet...")
def load_predictor(
    resolved_model_path: str,
    expected_hash: str,
) -> FruitDiseasePredictor:
    """Load one verified model instance per Streamlit worker."""

    del expected_hash
    return FruitDiseasePredictor(
        model_path=resolved_model_path,
        class_names_path=CLASS_NAMES_PATH,
        class_details_path=CLASS_DETAILS_PATH,
        manifest_path=MODEL_MANIFEST_PATH,
        app_config_path=APP_CONFIG_PATH,
        verify_hash=True,
    )


def image_key(source: str, data: bytes) -> str:
    return f"{source}:{hashlib.sha256(data).hexdigest()}"


def create_bundle(
    predictor: FruitDiseasePredictor,
    storage: StorageManager,
    image: Image.Image,
    source: str,
    original_name: str,
    include_gradcam: bool = True,
) -> dict[str, Any]:
    result = predictor.predict(image, top_k=3)
    overlay: Image.Image | None = None
    if include_gradcam:
        original, heatmap, _ = predictor.gradcam(
            image,
            class_index=result["predicted_index"],
        )
        overlay = predictor.create_gradcam_overlay(
            original,
            heatmap,
            alpha=float(APP_CONFIG["gradcam_alpha"]),
        )
    saved = storage.save_event(
        image=image,
        result=result,
        source=source,
        original_name=original_name,
        gradcam_overlay=overlay,
    )
    return {
        "image": image,
        "overlay": overlay,
        "result": result,
        "saved": saved,
        "original_name": original_name,
    }


def bundle_from_bytes(
    predictor: FruitDiseasePredictor,
    storage: StorageManager,
    data: bytes,
    source: str,
    original_name: str,
) -> dict[str, Any]:
    image = predictor.open_image(io.BytesIO(data))
    return create_bundle(
        predictor=predictor,
        storage=storage,
        image=image,
        source=source,
        original_name=original_name,
    )


def show_prediction(bundle: dict[str, Any], key_prefix: str) -> None:
    result = bundle["result"]
    image_column, result_column = st.columns([1.08, 1.0], gap="large")

    with image_column:
        st.image(
            bundle["image"],
            caption=f"Input: {bundle['original_name']}",
            width="stretch",
        )
        if bundle.get("overlay") is not None:
            with st.expander("Show Grad-CAM explanation", expanded=False):
                st.image(
                    bundle["overlay"],
                    caption=(
                        "Highlighted regions influenced this prediction. "
                        "This is not a lesion boundary."
                    ),
                    width="stretch",
                )

    with result_column:
        st.markdown('<div class="eyebrow">Prediction</div>', unsafe_allow_html=True)
        st.subheader(result["display_name"])
        metric_a, metric_b = st.columns(2)
        metric_a.metric("Confidence", f"{result['confidence']:.2%}")
        metric_b.metric("Top-two margin", f"{result['confidence_margin']:.2%}")
        st.progress(float(result["confidence"]))

        if result["needs_review"]:
            st.warning("Manual review recommended. " + " ".join(result["review_reasons"]))
        else:
            st.markdown(
                '<p class="review-ok">No configured review warning was triggered.</p>',
                unsafe_allow_html=True,
            )

        table = []
        for item in result["top_predictions"]:
            table.append(
                {
                    "Rank": item["rank"],
                    "Fruit": item["fruit"],
                    "Condition": item["condition"],
                    "Probability": f"{item['probability']:.4%}",
                    "Internal class": item["class_name"],
                }
            )
        st.dataframe(table, hide_index=True, width="stretch")

        metadata = bundle["saved"]["metadata"]
        st.caption(f"Saved event: `{metadata['event_id']}`")
        st.download_button(
            "Download this prediction JSON",
            data=json.dumps(metadata, indent=2),
            file_name=f"{metadata['event_id']}_prediction.json",
            mime="application/json",
            key=f"json-{key_prefix}-{metadata['event_id']}",
        )


manifest = load_json(MODEL_MANIFEST_PATH)
if "session_id" not in st.session_state:
    st.session_state.session_id = StorageManager.new_session_id()
if "processed_images" not in st.session_state:
    st.session_state.processed_images = {}

storage = StorageManager(data_directory(), st.session_state.session_id)

st.markdown(
    """
    <section class="hero">
      <h1>FruitDiseaseNet Studio</h1>
      <p>Residual SE-attention CNN, trained completely from scratch, now ready for image and live-camera inference.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

try:
    predictor = load_predictor(str(model_path()), str(manifest["sha256"]))
except Exception as error:
    st.error("FruitDiseaseNet could not be loaded safely.")
    st.exception(error)
    st.info(
        "Keep the supplied checkpoint at models/best_fruitdiseasenet.keras, "
        "or set FRUITDISEASENET_MODEL_PATH to its full path."
    )
    st.stop()

with st.sidebar:
    st.header("Model status")
    st.success("Checkpoint loaded and SHA-256 verified")
    st.caption(f"Model: `{predictor.model.name}`")
    st.caption(f"Classes: `{len(predictor.class_names)}`")
    st.caption("Input: `224 x 224 RGB`, raw 0 to 255")
    st.caption(f"Session: `{storage.session_id}`")
    st.divider()
    st.subheader("Saving")
    st.write("Uploads and camera snapshots are saved automatically after prediction.")
    st.caption(f"Data directory: `{storage.base_directory}`")
    st.info(
        "On many cloud hosts, local files disappear when the app restarts. "
        "Use a persistent volume or download the session ZIP."
    )
    st.divider()
    st.warning(
        "Research prototype. Softmax confidence is not proof of disease, and "
        "predictions should not replace expert inspection."
    )

overview_tab, upload_tab, snapshot_tab, live_tab, saved_tab = st.tabs(
    [
        "Overview",
        "Upload images",
        "Camera snapshot",
        "Live webcam",
        "Saved results",
    ]
)

with overview_tab:
    st.subheader("Deployment is ready")
    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric("Test accuracy", "99.06%")
    metric_2.metric("Macro F1", "99.06%")
    metric_3.metric("Output classes", "14")
    metric_4.metric("Model archive", "33.0 MB")

    left, right = st.columns([1.15, 1.0], gap="large")
    with left:
        st.markdown("### What this app does")
        st.write(
            "It classifies the complete image or webcam frame into one of the "
            "14 training labels. Uploads, browser camera snapshots, and manually "
            "saved live frames are recorded with prediction metadata."
        )
        st.markdown("### What it does not do")
        st.write(
            "This is full-frame classification, not object detection. It does "
            "not draw fruit bounding boxes or segment exact diseased areas. "
            "Grad-CAM only shows regions that influenced a prediction."
        )
        st.markdown("### Best testing practice")
        st.write(
            "Use one fruit per frame, good lighting, a sharp image, and a view "
            "where the affected surface is visible. Test field photos that were "
            "never included in the training dataset."
        )
    with right:
        st.markdown("### Supported labels")
        class_rows = [
            {
                "Internal label": name,
                "Display label": predictor.class_details[name]["display_name"],
            }
            for name in predictor.class_names
        ]
        st.dataframe(class_rows, hide_index=True, width="stretch", height=490)

with upload_tab:
    st.subheader("Test one or more image files")
    st.caption(
        "Accepted types: JPEG, PNG, WebP, and BMP. Each unique upload is saved once per browser session."
    )
    uploaded_files = st.file_uploader(
        "Choose fruit images",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        key="fruit-image-uploader",
    )
    if not uploaded_files:
        st.info("Choose one or more images to begin.")
    for uploaded_file in uploaded_files:
        raw = uploaded_file.getvalue()
        cache_key = image_key("upload", raw)
        st.divider()
        try:
            if cache_key not in st.session_state.processed_images:
                with st.spinner(f"Classifying and saving {uploaded_file.name}..."):
                    st.session_state.processed_images[cache_key] = bundle_from_bytes(
                        predictor,
                        storage,
                        raw,
                        "upload",
                        uploaded_file.name,
                    )
            show_prediction(
                st.session_state.processed_images[cache_key],
                key_prefix=cache_key[-12:],
            )
        except Exception as error:
            st.error(f"Could not process {uploaded_file.name}: {error}")

with snapshot_tab:
    st.subheader("Capture a browser-camera photograph")
    st.write(
        "Allow camera access, place one fruit clearly in view, then press the "
        "camera button. The captured image will be classified and saved automatically."
    )
    captured_file = st.camera_input(
        "Take a fruit photo",
        key="fruit-camera-snapshot",
    )
    if captured_file is not None:
        raw = captured_file.getvalue()
        cache_key = image_key("snapshot", raw)
        try:
            if cache_key not in st.session_state.processed_images:
                timestamp = datetime.now(timezone.utc).strftime("camera_%Y%m%dT%H%M%SZ.jpg")
                with st.spinner("Classifying and saving camera snapshot..."):
                    st.session_state.processed_images[cache_key] = bundle_from_bytes(
                        predictor,
                        storage,
                        raw,
                        "camera_snapshot",
                        timestamp,
                    )
            st.divider()
            show_prediction(
                st.session_state.processed_images[cache_key],
                key_prefix=cache_key[-12:],
            )
        except Exception as error:
            st.error(f"Could not process the camera snapshot: {error}")

with live_tab:
    st.subheader("Live webcam classification")
    st.write(
        "Press START and allow camera access. The outgoing video is annotated "
        "with the most recent prediction. Only frames saved with the button below are written to disk."
    )

    interval = st.slider(
        "Run inference every N frames",
        min_value=int(APP_CONFIG["webrtc"]["min_frame_interval"]),
        max_value=int(APP_CONFIG["webrtc"]["max_frame_interval"]),
        value=int(APP_CONFIG["webrtc"]["default_frame_interval"]),
        help="A larger number reduces CPU usage. A smaller number updates predictions faster.",
    )

    if (
        "live_inference_state" not in st.session_state
        or st.session_state.get("live_model_sha") != predictor.model_sha256
    ):
        st.session_state.live_inference_state = LiveInferenceState(
            predictor,
            process_every_n_frames=interval,
        )
        st.session_state.live_model_sha = predictor.model_sha256
    live_state: LiveInferenceState = st.session_state.live_inference_state
    live_state.set_interval(interval)

    try:
        rtc_config = rtc_configuration(st.secrets)
    except Exception:
        rtc_config = rtc_configuration(None)

    webrtc_context = webrtc_streamer(
        key="fruitdiseasenet-live-camera",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=rtc_config,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 1280},
                "height": {"ideal": 720},
                "facingMode": "environment",
            },
            "audio": False,
        },
        video_frame_callback=live_state.process_frame,
        async_processing=True,
    )

    button_column, status_column = st.columns([1, 1.4])
    with button_column:
        save_live = st.button(
            "Save current live frame",
            type="primary",
            width="stretch",
            disabled=not webrtc_context.state.playing,
        )
    with status_column:
        status = live_state.status()
        if webrtc_context.state.playing:
            latency = status.get("last_inference_seconds")
            detail = f" Last inference: {latency * 1000:.0f} ms." if latency else ""
            st.success("Camera stream is running." + detail)
        else:
            st.info("Camera stream is stopped. Press START above.")

    if save_live:
        snapshot = live_state.snapshot()
        if snapshot is None:
            st.warning("No classified live frame is ready yet. Wait for the first prediction and try again.")
        else:
            frame_image, frame_result = snapshot
            timestamp = datetime.now(timezone.utc).strftime("live_%Y%m%dT%H%M%S%fZ.jpg")
            with st.spinner("Saving the classified live frame..."):
                _, heatmap, _ = predictor.gradcam(
                    frame_image,
                    class_index=frame_result["predicted_index"],
                )
                overlay = predictor.create_gradcam_overlay(
                    frame_image,
                    heatmap,
                    alpha=float(APP_CONFIG["gradcam_alpha"]),
                )
                saved = storage.save_event(
                    image=frame_image,
                    result=frame_result,
                    source="live_webcam",
                    original_name=timestamp,
                    gradcam_overlay=overlay,
                )
                st.session_state.last_live_bundle = {
                    "image": frame_image,
                    "overlay": overlay,
                    "result": frame_result,
                    "saved": saved,
                    "original_name": timestamp,
                }
            st.success("Live frame, Grad-CAM, and prediction metadata were saved.")

    if "last_live_bundle" in st.session_state:
        st.divider()
        st.markdown("### Most recently saved live frame")
        show_prediction(st.session_state.last_live_bundle, key_prefix="live-latest")

    with st.expander("If the live camera cannot connect"):
        st.write(
            "Use HTTPS or localhost, grant browser permission, and verify that "
            "your firewall allows WebRTC. Some hosted networks also require a "
            "TURN server. Add TURN values in .streamlit/secrets.toml or the "
            "documented environment variables. The Camera snapshot tab remains a reliable fallback."
        )

with saved_tab:
    st.subheader("Current session archive")
    rows = storage.recent_rows(limit=200)
    if not rows:
        st.info("No images have been saved in this session yet.")
    else:
        st.write(f"Saved prediction events: **{len(rows)}**")
        display_rows = []
        for row in rows:
            display_rows.append(
                {
                    "Time (UTC)": row["created_at_utc"],
                    "Source": row["source"],
                    "Fruit": row["fruit"],
                    "Condition": row["condition"],
                    "Confidence": f"{float(row['confidence']):.2%}",
                    "Review": row["needs_review"],
                }
            )
        st.dataframe(display_rows, hide_index=True, width="stretch")
        archive = storage.session_zip()
        st.download_button(
            "Download all saved images and records",
            data=archive,
            file_name=f"{storage.session_id}.zip",
            mime="application/zip",
            type="primary",
            width="stretch",
        )
        st.caption(
            f"Archive size: {len(archive) / (1024 * 1024):.2f} MB. "
            f"Session directory: {storage.session_directory}"
        )

st.divider()
st.markdown(
    '<p class="footer-note">FruitDiseaseNet is an educational final-year project. '
    "Confirm important results with qualified agricultural inspection and real-world field testing.</p>",
    unsafe_allow_html=True,
)
