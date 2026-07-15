# FruitDiseaseNet Studio

FruitDiseaseNet Studio is a deployable Streamlit application for the supplied
`best_fruitdiseasenet.keras` checkpoint. It supports:

- one or many uploaded fruit images;
- still photographs captured with the browser camera;
- continuous webcam classification with an annotated video stream;
- saving a selected live frame together with its matching prediction;
- Grad-CAM overlays for saved predictions;
- top-three probabilities and manual-review warnings;
- image, JSON, and CSV persistence; and
- a downloadable ZIP containing all results from the current browser session.

The project already includes the real 33 MB model checkpoint. No separate
weight download is required.

## Important terminology

This model is a **14-class full-image classifier**. It assigns one label to the
whole image or webcam frame. It is not a bounding-box object detector and does
not segment exact diseased areas. Grad-CAM shows influential regions, not exact
lesion boundaries.

## Quick start

Use a 64-bit Python 3.12 installation. Python 3.11 also works with the pinned
libraries, but Python 3.12 is the tested target.

### Windows PowerShell or Command Prompt

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python check_setup.py
python -m streamlit run streamlit_app.py
```

You can later start the app by double-clicking `run_windows.bat` while the
virtual environment is active.

### Linux or macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python check_setup.py
./run_linux_mac.sh
```

Open `http://localhost:8501` if the browser does not open automatically.

The first installation is large because TensorFlow is included. A GPU is not
required for normal image or webcam inference.

`requirements.txt` pins the direct application dependencies and is the normal
cross-platform choice. `requirements-lock.txt` records every package from the
exact Python 3.12 Linux environment used for final verification.

## Verify before running

Run:

```bash
python check_setup.py
```

The check verifies the model SHA-256, loads the complete Keras architecture and
weights, validates the input and output contract, runs a synthetic prediction,
generates Grad-CAM, saves an image record, and builds a session ZIP. A healthy
installation ends with:

```text
SETUP CHECK PASSED
```

Dependency-light package checks can also run before TensorFlow is installed:

```bash
python -m unittest discover -s tests -v
```

## Using the app

### Upload images

Open **Upload images**, choose JPEG, PNG, WebP, or BMP files, and wait for the
results. Each unique file is classified and saved once in the current browser
session. The app shows the original, the top-three probabilities, review flags,
and a collapsible Grad-CAM overlay.

### Camera snapshot

Open **Camera snapshot**, grant browser camera permission, and take a picture.
The photograph is classified and saved automatically.

### Live webcam

Open **Live webcam**, press **START**, and grant permission. The browser sends
video frames through WebRTC and displays an annotated stream. The frame-interval
slider trades update speed for CPU usage.

Continuous video is not written to disk. Press **Save current live frame** to
save the most recently classified frame, its matching result, a Grad-CAM
overlay, and metadata. This avoids silently filling storage with duplicate
frames.

Camera access normally requires `https://` on a remote host. `localhost` is
treated as a secure origin by modern browsers.

### Saved results

Open **Saved results** to inspect the current session log and download all its
images and metadata as one ZIP.

## Saved-data layout

The default location is `data/saved/`. A typical result looks like this:

```text
data/saved/
└── session_20260716T101500Z_a1b2c3d4/
    ├── prediction_log.csv
    ├── upload/
    │   └── 20260716T101600123456Z_9f8e7d6c/
    │       ├── mango_leaf.jpg
    │       ├── mango_leaf_gradcam.jpg
    │       └── prediction.json
    ├── camera_snapshot/
    └── live_webcam/
```

The project also appends a combined `data/saved/prediction_log.csv`.

Images may contain personal or location-identifying background details. Obtain
consent before capturing people and apply an appropriate retention policy.

## Model loading and preprocessing

The supplied file is a complete Keras archive with model architecture and
weights. The app loads it using:

```python
keras.models.load_model(model_path, compile=False, safe_mode=True)
```

Startup verifies this exact SHA-256:

```text
671835a396bc7edf9544495d12264b1fc1f2844429947053167368c6ff66a25d
```

The model contains its own `rescale_to_0_1` and
`dataset_standardization` layers. The application resizes to `224 x 224` RGB
but leaves values in the raw `0-255` range. Do not divide pixels by 255 outside
the model, or preprocessing will be applied twice.

The misspelled internal label `black_spoted_apple` is deliberately preserved
because class order must remain identical to training. The interface displays
the human-friendly name “Apple: black spot.”

## Project structure

```text
FruitDiseaseNet_Streamlit_Deployment/
├── streamlit_app.py              Streamlit user interface
├── check_setup.py                End-to-end model and storage check
├── requirements.txt              Reproducible Python dependencies
├── requirements-lock.txt         Fully resolved verified Linux environment
├── runtime.txt                   Python 3.12 cloud hint
├── Dockerfile                    Container deployment
├── Procfile                      Process command for compatible hosts
├── render.yaml                   Render Blueprint with a persistent disk
├── README.md
├── MODEL_CARD.md
├── VERIFICATION_REPORT.md
├── config/
│   ├── app_config.json
│   ├── class_details.json
│   ├── class_names.json
│   └── model_manifest.json
├── models/
│   └── best_fruitdiseasenet.keras
├── src/
│   ├── inference.py
│   ├── live_camera.py
│   ├── settings.py
│   └── storage.py
├── data/
│   ├── README.md
│   └── saved/
├── tests/
│   └── test_project_contract.py
└── .streamlit/
    ├── config.toml
    └── secrets.toml.example
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository from this project. Keep
   `models/best_fruitdiseasenet.keras` in the repository.
2. In Streamlit Community Cloud, create an app from that repository and select
   `streamlit_app.py` as the entrypoint.
3. Select Python 3.12 if the deployment interface asks for a Python version.
4. Deploy and allow the first build enough time to install TensorFlow.
5. Open the HTTPS app URL and test **Camera snapshot** first.
6. If the live WebRTC stream cannot connect on the target network, configure a
   TURN server in the app secrets.

Community Cloud storage is not intended as permanent application storage. Use
the session ZIP download, or deploy to a host where a persistent disk can be
mounted and set `FRUITDISEASENET_DATA_DIR` to that mount.

The live camera uses `streamlit-webrtc`. Its project documentation explains
remote-network and TURN requirements:
<https://github.com/whitphx/streamlit-webrtc>

## Deploy with Docker

Build and run locally:

```bash
docker build -t fruitdiseasenet .
docker run --rm -p 8501:8501 \
  -v "$(pwd)/fruit-results:/app/data/saved" \
  fruitdiseasenet
```

On Windows PowerShell, use an absolute host path for the left side of `-v`.
Then open `http://localhost:8501`.

The included `render.yaml` defines a Docker web service and a 1 GB persistent
disk. Confirm current plan and disk pricing before creating the Render service.

## Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `FRUITDISEASENET_MODEL_PATH` | Override checkpoint location | `models/best_fruitdiseasenet.keras` |
| `FRUITDISEASENET_DATA_DIR` | Saved image and metadata directory | `data/saved` |
| `FRUITDISEASENET_STUN_URL` | WebRTC STUN URL | Google public STUN URL |
| `FRUITDISEASENET_TURN_URL` | Optional TURN URL | empty |
| `FRUITDISEASENET_TURN_USERNAME` | Optional TURN username | empty |
| `FRUITDISEASENET_TURN_CREDENTIAL` | Optional TURN credential | empty |
| `TF_CPP_MIN_LOG_LEVEL` | TensorFlow log filtering | `2` in the container |

For Streamlit secrets, copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml`, fill in values, and never commit the real file.

## Replacing the model later

Do not simply overwrite the checkpoint with an unrelated network. A replacement
must preserve or deliberately update all of these together:

- input shape and preprocessing;
- output count and exact class order;
- `config/class_names.json`;
- `config/class_details.json`;
- Grad-CAM layer name; and
- size and SHA-256 in `config/model_manifest.json`.

You can calculate a new hash with:

```bash
python -c "import hashlib,pathlib; p=pathlib.Path('models/best_fruitdiseasenet.keras'); print(hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_size)"
```

Then rerun both test commands and `check_setup.py`.

## Troubleshooting

### `Model integrity check failed`

The checkpoint does not match the supplied manifest, or it was corrupted in
transfer. Restore the included model. Update the manifest only when you
intentionally deploy a newly validated checkpoint.

### Camera permission is denied

Use the browser lock icon to allow the camera, reload the page, close other apps
that exclusively hold the webcam, and prefer Chrome, Edge, Firefox, or Safari.

### Snapshot works but live video does not

The live path uses WebRTC and can be blocked by restrictive firewalls or NAT.
Confirm HTTPS, test another network, and configure TURN for production. Snapshot
mode uses the simpler browser capture widget and is a useful fallback.

### The app is slow

The first prediction includes TensorFlow warm-up. Increase the live frame
interval, close other heavy applications, and keep one app worker per model
instance on memory-limited machines.

### Saved files disappear after deployment restarts

The platform is using an ephemeral filesystem. Mount persistent storage and set
`FRUITDISEASENET_DATA_DIR`, or download the session ZIP before restart.

## Responsible use

FruitDiseaseNet is a final-year-project research prototype. Its excellent held-
out test score does not guarantee performance on new farms, cameras, lighting,
cultivars, backgrounds, or disease stages. Review `MODEL_CARD.md` before making
claims about real-world performance.
