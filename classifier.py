"""Backward-compatibility re-export for ``src.inference.classifier``."""

from src.inference.classifier import (
    ALLOWED_IMAGE_FORMATS,
    BaseClassifier,
    DEFAULT_CLASS_NAMES,
    ImageValidationError,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    WasteClassifier,
    load_uploaded_image,
    resolve_model_path,
)

__all__ = [
    "ALLOWED_IMAGE_FORMATS",
    "BaseClassifier",
    "DEFAULT_CLASS_NAMES",
    "ImageValidationError",
    "MAX_IMAGE_PIXELS",
    "MAX_UPLOAD_BYTES",
    "WasteClassifier",
    "load_uploaded_image",
    "resolve_model_path",
]
