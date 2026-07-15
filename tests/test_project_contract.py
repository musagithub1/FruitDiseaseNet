"""Dependency-light checks for the packaged deployment project."""

from __future__ import annotations

import hashlib
import json
import py_compile
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
MODEL = ROOT / "models" / "best_fruitdiseasenet.keras"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class ProjectContractTests(unittest.TestCase):
    def test_required_files_exist(self) -> None:
        required = [
            ROOT / "streamlit_app.py",
            ROOT / "requirements.txt",
            ROOT / "README.md",
            ROOT / "MODEL_CARD.md",
            ROOT / "VERIFICATION_REPORT.md",
            ROOT / "src" / "inference.py",
            ROOT / "src" / "live_camera.py",
            ROOT / "src" / "storage.py",
            MODEL,
        ]
        for path in required:
            self.assertTrue(path.is_file(), str(path))

    def test_model_hash_and_size(self) -> None:
        manifest = read_json(CONFIG / "model_manifest.json")
        digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
        self.assertEqual(digest, manifest["sha256"])
        self.assertEqual(MODEL.stat().st_size, manifest["size_bytes"])

    def test_complete_keras_archive(self) -> None:
        with zipfile.ZipFile(MODEL) as archive:
            self.assertIsNone(archive.testzip())
            names = set(archive.namelist())
            self.assertTrue({"metadata.json", "config.json", "model.weights.h5"} <= names)
            metadata = json.loads(archive.read("metadata.json"))
            model_config = json.loads(archive.read("config.json"))
        manifest = read_json(CONFIG / "model_manifest.json")
        self.assertEqual(metadata["keras_version"], manifest["keras_saved_version"])
        self.assertEqual(model_config["config"]["name"], manifest["model_name"])

    def test_class_contract(self) -> None:
        names = read_json(CONFIG / "class_names.json")
        details = read_json(CONFIG / "class_details.json")
        manifest = read_json(CONFIG / "model_manifest.json")
        self.assertEqual(len(names), 14)
        self.assertEqual(len(names), manifest["output_classes"])
        self.assertEqual(set(names), set(details))
        self.assertEqual(names[1], "black_spoted_apple")

    def test_python_files_compile(self) -> None:
        paths = [ROOT / "streamlit_app.py", ROOT / "check_setup.py"]
        paths.extend((ROOT / "src").glob("*.py"))
        for path in paths:
            py_compile.compile(str(path), doraise=True)

    def test_model_preprocessing_contract_is_documented(self) -> None:
        manifest = read_json(CONFIG / "model_manifest.json")
        self.assertEqual(manifest["input_range"], "0-255")
        self.assertIn("rescale_to_0_1", manifest["required_layers"])
        source = (ROOT / "src" / "inference.py").read_text(encoding="utf-8")
        self.assertIn("training=False", source)
        self.assertNotIn("array / 255", source)


if __name__ == "__main__":
    unittest.main()
