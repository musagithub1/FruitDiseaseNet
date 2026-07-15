# Verification Report

Verification date: 2026-07-16

This package was tested in a clean 64-bit Python 3.12.13 virtual environment.

## Runtime resolved successfully

| Component | Verified version |
|---|---:|
| TensorFlow | 2.21.0 |
| Keras | 3.13.2 |
| Streamlit | 1.59.2 |
| streamlit-webrtc | 0.76.0 |
| aiortc | 1.15.0 |
| PyAV | 17.0.0 |
| NumPy | 2.2.6 |

`python -m pip check` reported no broken requirements.

PyAV 17 is intentional. PyAV 18 conflicts with the current supported range of
the WebRTC engine used by `streamlit-webrtc`.

## Checkpoint contract

- SHA-256 matched the model manifest.
- The `.keras` ZIP archive passed its integrity test.
- `metadata.json`, `config.json`, and `model.weights.h5` were present.
- Keras saved version was 3.13.2.
- Full model load with `compile=False` and `safe_mode=True` passed.
- Model name was `FruitDiseaseNet`.
- Input shape was `[None, 224, 224, 3]`.
- Output shape was `[None, 14]`.
- Loaded layer count was 82.
- Required preprocessing, Grad-CAM, and output layers were present.

## Inference and explanation

- Synthetic RGB prediction completed.
- The 14 softmax outputs were finite and summed to `0.99999994`.
- Grad-CAM completed at a feature-map resolution of `14 x 14`.
- Grad-CAM overlay generation returned the original image dimensions.
- A real mango crop from the supplied result imagery completed and predicted
  `Mango: fresh` with approximately 99.83% confidence.

## Saving and export

- Image JPEG writing passed.
- Grad-CAM JPEG writing passed.
- Prediction JSON writing passed.
- Session and combined CSV logging passed.
- Session ZIP creation passed.
- The upload UI path automatically saved exactly one record for one unique
  uploaded image during the test.

## Streamlit and camera workflow

- Headless application render completed with zero Streamlit exceptions after
  replacing the browser-only WebRTC component with a test stub.
- All five tabs rendered: Overview, Upload images, Camera snapshot, Live webcam,
  and Saved results.
- A synthetic PyAV video frame passed through the real live callback.
- The annotated output retained its `640 x 480` dimensions.
- The frame returned by the live snapshot holder matched its prediction.
- A real Streamlit server returned HTTP 200 from `/_stcore/health` and `/`.

A physical webcam cannot be opened inside the packaging container. Browser
camera behavior still depends on user permission, HTTPS or localhost, firewall
rules, and WebRTC connectivity. The callback, frame conversion, model call,
annotation, matching snapshot, and server layers were all exercised without a
physical camera.

## Dependency-light package tests

Six project-contract tests passed:

1. required files;
2. model hash and size;
3. complete Keras archive;
4. exact 14-class mapping;
5. Python compilation; and
6. embedded-preprocessing contract.
