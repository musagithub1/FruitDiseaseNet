# Saved inference data

At runtime the application creates one folder per browser session inside
`data/saved/`. Each prediction event contains:

- the tested image as a high-quality JPEG;
- a Grad-CAM overlay when generated;
- `prediction.json` with the top-three probabilities and review flags; and
- session and application-level CSV logs.

Set `FRUITDISEASENET_DATA_DIR` to a mounted persistent volume in production.
Without persistent storage, many cloud platforms remove these files when the
container restarts. The app also provides a session ZIP download.
