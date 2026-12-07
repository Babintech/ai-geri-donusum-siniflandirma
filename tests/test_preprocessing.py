"""Unit tests for WasteClassifier image preprocessing."""

import numpy as np
from PIL import Image
import pytest

from src.inference.classifier import DEFAULT_CLASS_NAMES, WasteClassifier


@pytest.fixture
def classifier() -> WasteClassifier:
    """Create a WasteClassifier instance without loading weights."""
    return WasteClassifier(
        model_path="unused.keras",
        class_names=DEFAULT_CLASS_NAMES,
        target_size=(224, 224),
        load_on_init=False,
    )


class TestPreprocessing:
    """Verify WasteClassifier._preprocess_image behavior."""

    def test_resize_and_batch_shape(self, classifier: WasteClassifier) -> None:
        """Non-224x224 RGB images resize to (1, 224, 224, 3) float32."""
        image = Image.new("RGB", (640, 480), color=(128, 64, 32))
        tensor = classifier._preprocess_image(image)

        assert tensor.shape == (1, 224, 224, 3)
        assert tensor.dtype == np.float32

    def test_rgba_conversion_to_rgb(self, classifier: WasteClassifier) -> None:
        """4-channel RGBA images drop the alpha channel during conversion."""
        rgba_image = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        tensor = classifier._preprocess_image(rgba_image)

        assert tensor.shape == (1, 224, 224, 3)
        assert np.allclose(tensor[0, 0, 0], [1.0, 0.0, 0.0])

    def test_grayscale_conversion_to_rgb(
        self, classifier: WasteClassifier
    ) -> None:
        """Single-channel grayscale images expand cleanly to 3 RGB channels."""
        gray_image = Image.new("L", (64, 64), color=255)
        tensor = classifier._preprocess_image(gray_image)

        assert tensor.shape == (1, 224, 224, 3)
        assert np.allclose(tensor, 1.0)

    def test_normalization_bounds(self, classifier: WasteClassifier) -> None:
        """Pixel values map from [0, 255] into [0.0, 1.0]."""
        black = classifier._preprocess_image(
            Image.new("RGB", (32, 32), color=(0, 0, 0))
        )
        white = classifier._preprocess_image(
            Image.new("RGB", (32, 32), color=(255, 255, 255))
        )

        assert black.min() == pytest.approx(0.0)
        assert black.max() == pytest.approx(0.0)
        assert white.min() == pytest.approx(1.0)
        assert white.max() == pytest.approx(1.0)

    def test_custom_target_size(self) -> None:
        """Custom target_size controls the spatial output dimensions."""
        custom = WasteClassifier(
            model_path="unused.keras",
            target_size=(128, 96),
            load_on_init=False,
        )
        tensor = custom._preprocess_image(Image.new("RGB", (50, 50)))

        # PIL resize takes (width, height) -> NumPy shape is (height, width)
        assert tensor.shape == (1, 96, 128, 3)

    def test_default_class_order(self) -> None:
        """Default class labels match alphabetical training folder order."""
        assert DEFAULT_CLASS_NAMES == [
            "Cardboard",
            "Glass",
            "Metal",
            "Paper",
            "Plastic",
            "Trash",
        ]
