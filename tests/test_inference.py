"""Unit tests for model loading, inference interface, and path resolution."""

from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import pytest

import classifier as legacy_classifier
from src.inference.classifier import (
    BaseClassifier,
    DEFAULT_CLASS_NAMES,
    WasteClassifier,
    resolve_model_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyKerasModel:
    """Minimal stand-in for a Keras model with a predict() method."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = np.array([scores], dtype=np.float32)

    def predict(self, batch: np.ndarray) -> np.ndarray:
        assert batch.ndim == 4
        return self._scores


class TestWasteClassifierInference:
    """Verify model validation, prediction outputs, and error handling."""

    def test_empty_class_names_rejected(self) -> None:
        """Initializing with an empty class list raises ValueError."""
        with pytest.raises(ValueError, match="at least one label"):
            WasteClassifier(
                model_path="unused.keras",
                class_names=[],
                load_on_init=False,
            )

    def test_predict_without_loaded_model_raises(self) -> None:
        """Calling predict before loading a model raises ValueError."""
        clf = WasteClassifier(model_path="unused.keras", load_on_init=False)
        with pytest.raises(ValueError, match="not loaded"):
            clf.predict(Image.new("RGB", (64, 64)))

    def test_predict_and_predict_proba(self) -> None:
        """predict and predict_proba map softmax scores to labels."""
        clf = WasteClassifier(model_path="unused.keras", load_on_init=False)
        clf.model = _DummyKerasModel([0.05, 0.72, 0.08, 0.05, 0.07, 0.03])

        image = Image.new("RGB", (64, 64), color=(10, 20, 30))
        label, confidence = clf.predict(image)
        proba = clf.predict_proba(image)

        assert label == "Glass"
        assert isinstance(confidence, float)
        assert confidence == pytest.approx(72.0, rel=1e-4)
        assert set(proba.keys()) == set(DEFAULT_CLASS_NAMES)
        assert sum(proba.values()) == pytest.approx(100.0, rel=1e-4)

    def test_predict_class_count_mismatch_raises(self) -> None:
        """Mismatched output vector length raises ValueError."""
        clf = WasteClassifier(
            model_path="unused.keras",
            class_names=["Cardboard", "Glass"],
            load_on_init=False,
        )
        clf.model = _DummyKerasModel([0.1, 0.2, 0.7])

        with pytest.raises(ValueError, match="expected 2"):
            clf.predict(Image.new("RGB", (64, 64)))

    def test_load_model_missing_file_raises(self, tmp_path: Path) -> None:
        """Missing model file raises FileNotFoundError."""
        missing = tmp_path / "does_not_exist.keras"
        with pytest.raises(FileNotFoundError):
            WasteClassifier(model_path=missing)

    def test_load_model_invalid_archive_raises(self, tmp_path: Path) -> None:
        """Non-zip file raises ValueError before invoking TensorFlow."""
        bad_file = tmp_path / "corrupt.keras"
        bad_file.write_text("not a zip archive", encoding="utf-8")

        with pytest.raises(ValueError, match="not a valid .keras archive"):
            WasteClassifier(model_path=bad_file)

    def test_load_model_valid_archive_with_mock_loader(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Valid .keras zip archive delegates to _load_keras_model."""
        archive = tmp_path / "mock.keras"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("metadata.json", '{"keras_version": "3.13.2"}')

        dummy = _DummyKerasModel([0.9, 0.02, 0.02, 0.02, 0.02, 0.02])
        monkeypatch.setattr(
            WasteClassifier,
            "_load_keras_model",
            lambda self, path: dummy,
        )

        clf = WasteClassifier(model_path=archive)
        assert clf.model is dummy
        label, confidence = clf.predict(Image.new("RGB", (32, 32)))
        assert label == "Cardboard"
        assert confidence == pytest.approx(90.0, rel=1e-4)

    def test_load_model_wraps_loader_exceptions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unexpected Keras loading errors are wrapped in RuntimeError."""
        archive = tmp_path / "broken_graph.keras"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("metadata.json", "{}")

        def _failing_loader(self: WasteClassifier, path: Path) -> None:
            raise OSError("corrupt weights")

        monkeypatch.setattr(
            WasteClassifier, "_load_keras_model", _failing_loader
        )

        with pytest.raises(RuntimeError, match="Failed to load model"):
            WasteClassifier(model_path=archive)


class TestCompatibilityAndPaths:
    """Verify backward-compatibility exports and model path resolution."""

    def test_root_classifier_shim_exports(self) -> None:
        """Root classifier.py re-exports the exact classes from src."""
        assert legacy_classifier.BaseClassifier is BaseClassifier
        assert legacy_classifier.WasteClassifier is WasteClassifier

    def test_resolve_model_path_prefers_env_var(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """WASTE_MODEL_PATH overrides default search locations."""
        custom = tmp_path / "custom.keras"
        monkeypatch.setenv("WASTE_MODEL_PATH", str(custom))

        assert resolve_model_path(base_dir=tmp_path) == custom

    def test_resolve_model_path_finds_model_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """resolve_model_path locates model/akilli_kutu_model.keras."""
        monkeypatch.delenv("WASTE_MODEL_PATH", raising=False)
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        target = model_dir / "akilli_kutu_model.keras"
        with zipfile.ZipFile(target, "w") as zf:
            zf.writestr("metadata.json", "{}")

        assert resolve_model_path(base_dir=tmp_path) == target

    def test_bundled_model_archive_integrity(self) -> None:
        """Repository model file exists and contains required Keras entries."""
        model_path = REPO_ROOT / "model" / "akilli_kutu_model.keras"
        assert model_path.is_file()
        assert zipfile.is_zipfile(model_path)

        with zipfile.ZipFile(model_path, "r") as zf:
            names = set(zf.namelist())
        assert {"metadata.json", "config.json", "model.weights.h5"} <= names
