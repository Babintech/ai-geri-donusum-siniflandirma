"""Backward-compatibility re-export for ``src.inference.classifier``."""

from src.inference.classifier import (
    BaseClassifier,
    DEFAULT_CLASS_NAMES,
    WasteClassifier,
    resolve_model_path,
)

__all__ = [
    "BaseClassifier",
    "DEFAULT_CLASS_NAMES",
    "WasteClassifier",
    "resolve_model_path",
]
