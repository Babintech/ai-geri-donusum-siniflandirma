"""Waste classification inference module.

Defines the abstract ``BaseClassifier`` interface, the MobileNetV2-based
``WasteClassifier`` implementation, and model path resolution helpers for
local inference.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
from pathlib import Path
from typing import Any, Sequence
import zipfile

import numpy as np
from PIL import Image

# Alphabetical order matching the training directory layout:
# ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
DEFAULT_CLASS_NAMES: list[str] = [
    "Cardboard",
    "Glass",
    "Metal",
    "Paper",
    "Plastic",
    "Trash",
]

DEFAULT_MODEL_FILENAME = "akilli_kutu_model.keras"


def resolve_model_path(
    base_dir: Path | None = None,
    env_var: str = "WASTE_MODEL_PATH",
) -> Path:
    """Resolve the local path to the trained ``.keras`` model file.

    Checks the ``WASTE_MODEL_PATH`` environment variable first (if set),
    then searches standard local locations relative to ``base_dir``.

    Args:
        base_dir: Repository or application root directory. Defaults to
            the repository root inferred from this module's location.
        env_var: Environment variable name for an explicit model path.

    Returns:
        Resolved ``Path`` to the first valid ``.keras`` archive found,
        or the default expected path if none exists yet.
    """
    override = os.environ.get(env_var, "").strip()
    if override:
        return Path(override).expanduser()

    root = (
        Path(base_dir).resolve()
        if base_dir is not None
        else Path(__file__).resolve().parents[2]
    )
    candidates = [
        root / "model" / DEFAULT_MODEL_FILENAME,
        root / DEFAULT_MODEL_FILENAME,
    ]

    for candidate in candidates:
        if candidate.is_file() and zipfile.is_zipfile(candidate):
            return candidate
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


class BaseClassifier(ABC):
    """Abstract base class for image classification models."""

    def __init__(self, class_names: Sequence[str]) -> None:
        """Initialize the classifier with ordered output class labels.

        Args:
            class_names: Non-empty sequence of class names matching the
                model's softmax output indices.

        Raises:
            ValueError: If ``class_names`` is empty.
        """
        names = list(class_names)
        if not names:
            raise ValueError("class_names must contain at least one label.")
        self.class_names: list[str] = names
        self.model: Any | None = None

    @abstractmethod
    def load_model(self, model_path: str | Path) -> None:
        """Load model weights from disk."""

    @abstractmethod
    def _preprocess_image(self, image: Image.Image) -> np.ndarray:
        """Convert a PIL image into a batched model input tensor."""

    def predict_proba(self, image: Image.Image) -> dict[str, float]:
        """Run inference and return per-class confidence percentages.

        Args:
            image: Input PIL image.

        Returns:
            Mapping from class label to confidence percentage in [0, 100].

        Raises:
            ValueError: If the model is not loaded or its output size
                does not match ``class_names``.
        """
        if self.model is None:
            raise ValueError("Model is not loaded.")

        processed_img = self._preprocess_image(image)
        predictions = self.model.predict(processed_img)
        scores = np.asarray(predictions[0], dtype=float)

        if scores.ndim != 1 or len(scores) != len(self.class_names):
            raise ValueError(
                f"Model returned {scores.size} class scores, expected "
                f"{len(self.class_names)}."
            )

        return {
            label: float(score) * 100.0
            for label, score in zip(self.class_names, scores)
        }

    def predict(self, image: Image.Image) -> tuple[str, float]:
        """Classify an image and return ``(label, confidence_percent)``.

        Args:
            image: Input PIL image.

        Returns:
            Tuple containing the highest-scoring class label and its
            confidence percentage in [0, 100].
        """
        probabilities = self.predict_proba(image)
        best_label = max(probabilities, key=probabilities.__getitem__)
        return best_label, probabilities[best_label]


class WasteClassifier(BaseClassifier):
    """MobileNetV2-based waste classifier for local Keras inference.

    Loads a Keras 3 ``.keras`` archive, resizes input images to
    ``target_size`` (default ``224x224``), normalizes pixels to
    ``[0.0, 1.0]``, and produces predictions across the configured waste
    categories.
    """

    def __init__(
        self,
        model_path: str | Path,
        class_names: Sequence[str] | None = None,
        target_size: tuple[int, int] = (224, 224),
        load_on_init: bool = True,
    ) -> None:
        """Initialize ``WasteClassifier`` and optionally load the model.

        Args:
            model_path: Path to the trained ``.keras`` model file.
            class_names: Ordered class labels. Defaults to
                ``DEFAULT_CLASS_NAMES``.
            target_size: ``(width, height)`` input size expected by the
                model. Defaults to ``(224, 224)``.
            load_on_init: Whether to load the model immediately during
                initialization. Defaults to ``True``.
        """
        labels = (
            DEFAULT_CLASS_NAMES if class_names is None else class_names
        )
        super().__init__(class_names=labels)
        self.model_path = str(model_path)
        self.target_size = target_size

        if load_on_init:
            self.load_model(self.model_path)

    def _load_keras_model(self, model_file: Path) -> Any:
        """Import TensorFlow lazily and load a ``.keras`` model file."""
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError(
                "TensorFlow is not installed. Install runtime dependencies "
                "with 'pip install -r requirements.txt'."
            ) from exc

        return tf.keras.models.load_model(str(model_file))

    def load_model(self, model_path: str | Path) -> None:
        """Validate and load a Keras 3 ``.keras`` archive from disk.

        Args:
            model_path: Path to the ``.keras`` file.

        Raises:
            FileNotFoundError: If ``model_path`` does not exist.
            ValueError: If ``model_path`` is not a valid zip archive.
            RuntimeError: If TensorFlow is missing or model loading fails.
        """
        model_file = Path(model_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        if not zipfile.is_zipfile(model_file):
            raise ValueError(
                f"Model file is not a valid .keras archive: {model_file}"
            )

        try:
            self.model = self._load_keras_model(model_file)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model '{model_file}': {exc}"
            ) from exc

    def _preprocess_image(self, image: Image.Image) -> np.ndarray:
        """Resize and normalize a PIL image to match training preprocessing.

        Args:
            image: Raw input PIL image (any color mode).

        Returns:
            Float32 NumPy array of shape ``(1, height, width, 3)`` with
            values in ``[0.0, 1.0]``.
        """
        if image.mode != "RGB":
            image = image.convert("RGB")

        resized = image.resize(self.target_size)
        img_array = np.asarray(resized, dtype=np.float32) / 255.0
        return np.expand_dims(img_array, axis=0)
