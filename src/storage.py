"""Local persistence for tested images and prediction metadata."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image


_WRITE_LOCK = threading.RLock()
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def safe_name(value: str, fallback: str = "fruit_image") -> str:
    cleaned = _SAFE_NAME.sub("_", Path(value).stem).strip("._-")
    return (cleaned or fallback)[:80]


class StorageManager:
    """Save each inference event in a self-contained session folder."""

    CSV_FIELDS = [
        "event_id",
        "created_at_utc",
        "source",
        "original_name",
        "fruit",
        "condition",
        "predicted_class",
        "confidence",
        "confidence_margin",
        "needs_review",
        "image_path",
        "gradcam_path",
    ]

    def __init__(self, base_directory: str | Path, session_id: str) -> None:
        self.base_directory = Path(base_directory).expanduser().resolve()
        self.session_id = safe_name(session_id, "session")
        self.session_directory = self.base_directory / self.session_id
        self.session_directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_session_id() -> str:
        stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
        return f"session_{stamp}_{uuid.uuid4().hex[:8]}"

    @staticmethod
    def _save_jpeg(image: Image.Image, path: Path) -> None:
        image.convert("RGB").save(
            path,
            format="JPEG",
            quality=95,
            optimize=True,
        )

    @staticmethod
    def _append_csv(path: Path, row: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists() and path.stat().st_size > 0
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=StorageManager.CSV_FIELDS,
                extrasaction="ignore",
            )
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def save_event(
        self,
        image: Image.Image,
        result: dict[str, Any],
        source: str,
        original_name: str,
        gradcam_overlay: Image.Image | None = None,
    ) -> dict[str, Any]:
        """Save an image, optional explanation, JSON, and CSV log row."""

        created = utc_now()
        event_id = f"{created.strftime('%Y%m%dT%H%M%S%fZ')}_{uuid.uuid4().hex[:8]}"
        source_name = safe_name(source, "unknown")
        event_directory = self.session_directory / source_name / event_id
        event_directory.mkdir(parents=True, exist_ok=False)

        base_name = safe_name(original_name)
        image_path = event_directory / f"{base_name}.jpg"
        gradcam_path = event_directory / f"{base_name}_gradcam.jpg"
        metadata_path = event_directory / "prediction.json"

        with _WRITE_LOCK:
            self._save_jpeg(image, image_path)
            if gradcam_overlay is not None:
                self._save_jpeg(gradcam_overlay, gradcam_path)

            image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
            metadata: dict[str, Any] = {
                "event_id": event_id,
                "session_id": self.session_id,
                "created_at_utc": created.isoformat(),
                "source": source_name,
                "original_name": original_name,
                "saved_image": str(image_path.relative_to(self.base_directory)),
                "saved_gradcam": (
                    str(gradcam_path.relative_to(self.base_directory))
                    if gradcam_overlay is not None
                    else None
                ),
                "saved_image_sha256": image_hash,
                "prediction": result,
            }
            metadata_path.write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            row = {
                "event_id": event_id,
                "created_at_utc": created.isoformat(),
                "source": source_name,
                "original_name": original_name,
                "fruit": result.get("fruit", ""),
                "condition": result.get("condition", ""),
                "predicted_class": result.get("predicted_class", ""),
                "confidence": f"{float(result.get('confidence', 0.0)):.8f}",
                "confidence_margin": f"{float(result.get('confidence_margin', 0.0)):.8f}",
                "needs_review": bool(result.get("needs_review", False)),
                "image_path": metadata["saved_image"],
                "gradcam_path": metadata["saved_gradcam"] or "",
            }
            self._append_csv(self.session_directory / "prediction_log.csv", row)
            self._append_csv(self.base_directory / "prediction_log.csv", row)

        return {
            "event_id": event_id,
            "event_directory": str(event_directory),
            "image_path": str(image_path),
            "gradcam_path": str(gradcam_path) if gradcam_overlay is not None else None,
            "metadata_path": str(metadata_path),
            "metadata": metadata,
        }

    def recent_rows(self, limit: int = 100) -> list[dict[str, str]]:
        log_path = self.session_directory / "prediction_log.csv"
        if not log_path.is_file():
            return []
        with _WRITE_LOCK, log_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        return list(reversed(rows[-max(1, int(limit)) :]))

    def file_count(self) -> int:
        return sum(1 for path in self.session_directory.rglob("*") if path.is_file())

    def session_zip(self) -> bytes:
        """Return the current session as an in-memory ZIP download."""

        buffer = io.BytesIO()
        with _WRITE_LOCK, zipfile.ZipFile(
            buffer,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as archive:
            for path in sorted(self.session_directory.rglob("*")):
                if path.is_file():
                    archive.write(
                        path,
                        arcname=str(Path(self.session_id) / path.relative_to(self.session_directory)),
                    )
        return buffer.getvalue()

    def clear_session(self) -> None:
        """Delete only this browser session's saved directory."""

        with _WRITE_LOCK:
            if self.session_directory.exists():
                shutil.rmtree(self.session_directory)
            self.session_directory.mkdir(parents=True, exist_ok=True)
