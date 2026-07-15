"""Central paths and configuration helpers for FruitDiseaseNet."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"
APP_CONFIG_PATH = CONFIG_DIR / "app_config.json"
CLASS_NAMES_PATH = CONFIG_DIR / "class_names.json"
CLASS_DETAILS_PATH = CONFIG_DIR / "class_details.json"
MODEL_MANIFEST_PATH = CONFIG_DIR / "model_manifest.json"


def load_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""

    return json.loads(path.read_text(encoding="utf-8"))


APP_CONFIG: dict[str, Any] = load_json(APP_CONFIG_PATH)


def model_path() -> Path:
    """Return the configured model path, allowing an environment override."""

    configured = os.environ.get(
        "FRUITDISEASENET_MODEL_PATH",
        str(APP_CONFIG["model_path"]),
    )
    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def data_directory() -> Path:
    """Return the writable directory used for saved images and metadata."""

    configured = os.environ.get(
        "FRUITDISEASENET_DATA_DIR",
        str(APP_CONFIG["data_directory"]),
    )
    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _secret_value(
    secrets: Mapping[str, Any] | None,
    section: str,
    key: str,
) -> str:
    if not secrets:
        return ""
    try:
        values = secrets.get(section, {})
        return str(values.get(key, "")).strip()
    except (AttributeError, KeyError, TypeError):
        return ""


def rtc_configuration(
    secrets: Mapping[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build STUN and optional TURN configuration for browser WebRTC."""

    stun_url = (
        os.environ.get("FRUITDISEASENET_STUN_URL", "").strip()
        or _secret_value(secrets, "webrtc", "stun_url")
        or str(APP_CONFIG["webrtc"]["stun_url"])
    )
    servers: list[dict[str, Any]] = [{"urls": [stun_url]}]

    turn_url = (
        os.environ.get("FRUITDISEASENET_TURN_URL", "").strip()
        or _secret_value(secrets, "webrtc", "turn_url")
    )
    turn_username = (
        os.environ.get("FRUITDISEASENET_TURN_USERNAME", "").strip()
        or _secret_value(secrets, "webrtc", "turn_username")
    )
    turn_credential = (
        os.environ.get("FRUITDISEASENET_TURN_CREDENTIAL", "").strip()
        or _secret_value(secrets, "webrtc", "turn_credential")
    )
    if turn_url:
        turn_server: dict[str, Any] = {"urls": [turn_url]}
        if turn_username:
            turn_server["username"] = turn_username
        if turn_credential:
            turn_server["credential"] = turn_credential
        servers.append(turn_server)

    return {"iceServers": servers}
