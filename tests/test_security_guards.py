"""Security unit tests for upload guards, image limits, and safe model load."""

import io
import json
from pathlib import Path
import struct
import sys
import types
import zipfile
import zlib

from PIL import Image
import pytest

from src.inference.classifier import (
    ImageValidationError,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    WasteClassifier,
    load_uploaded_image,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _encode_image(
    size: tuple[int, int] = (32, 32),
    fmt: str = "PNG",
    color: tuple[int, int, int] = (10, 20, 30),
) -> bytes:
    """Serialize a small synthetic PIL image into bytes."""
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format=fmt)
    return buf.getvalue()


def _make_png_with_ihdr_dimensions(width: int, height: int) -> bytes:
    """Build a minimal PNG header claiming arbitrary dimensions."""
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
    ihdr_chunk = (
        struct.pack(">I", len(ihdr_data))
        + b"IHDR"
        + ihdr_data
        + struct.pack(">I", ihdr_crc)
    )
    iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
    iend_chunk = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
    return signature + ihdr_chunk + iend_chunk


class _SizedStream(io.BytesIO):
    """BytesIO subclass mimicking Streamlit UploadedFile's .size attribute."""

    def __init__(self, payload: bytes, reported_size: int | None = None):
        super().__init__(payload)
        self.size = len(payload) if reported_size is None else reported_size


class TestUploadAndImageBombGuards:
    """Verify byte-size caps, pixel limits, and corrupt-file rejection."""

    def test_global_limits_configured(self) -> None:
        """Module enforces 10 MiB upload cap and 25 MP Pillow pixel cap."""
        assert MAX_UPLOAD_BYTES == 10 * 1024 * 1024
        assert MAX_IMAGE_PIXELS == 25_000_000
        assert Image.MAX_IMAGE_PIXELS == MAX_IMAGE_PIXELS

    @pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
    def test_valid_image_upload_succeeds(self, fmt: str) -> None:
        """Valid PNG and JPEG uploads decode cleanly from streams and bytes."""
        payload = _encode_image(size=(48, 36), fmt=fmt)

        img_from_stream = load_uploaded_image(_SizedStream(payload))
        assert img_from_stream.size == (48, 36)
        assert img_from_stream.format == fmt

        img_from_bytes = load_uploaded_image(payload)
        assert img_from_bytes.size == (48, 36)

    def test_empty_upload_rejected(self) -> None:
        """Empty bytes or streams raise ImageValidationError."""
        with pytest.raises(ImageValidationError, match="empty"):
            load_uploaded_image(b"")

        with pytest.raises(ImageValidationError, match="empty"):
            load_uploaded_image(_SizedStream(b""))

    def test_oversized_bytes_rejected_before_decoding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Uploads exceeding max_bytes fail before Image.open is called."""

        def _fail_open(*args, **kwargs):
            raise AssertionError("Image.open must not run on oversized files")

        monkeypatch.setattr(Image, "open", _fail_open)

        with pytest.raises(ImageValidationError, match="maximum allowed size"):
            load_uploaded_image(b"x" * 1025, max_bytes=1024)

    def test_oversized_stream_rejected_by_reported_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Streams reporting size > max_bytes fail fast without decoding."""

        def _fail_open(*args, **kwargs):
            raise AssertionError("Image.open must not run on oversized files")

        monkeypatch.setattr(Image, "open", _fail_open)

        stream = _SizedStream(b"small", reported_size=MAX_UPLOAD_BYTES + 1)
        with pytest.raises(ImageValidationError, match="maximum allowed size"):
            load_uploaded_image(stream)

    def test_oversized_stream_with_spoofed_size_still_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bounded stream reads reject payloads even if .size is spoofed."""

        def _fail_open(*args, **kwargs):
            raise AssertionError("Image.open must not run on oversized files")

        monkeypatch.setattr(Image, "open", _fail_open)

        stream = _SizedStream(b"A" * 2049, reported_size=10)
        with pytest.raises(ImageValidationError, match="maximum allowed size"):
            load_uploaded_image(stream, max_bytes=2048)

    def test_decompression_bomb_rejected_on_open(self) -> None:
        """Extreme pixel header triggering Pillow DecompressionBombError."""
        # 10,000 x 10,000 = 100 MP > 2 * MAX_IMAGE_PIXELS (50 MP)
        bomb_png = _make_png_with_ihdr_dimensions(10_000, 10_000)

        with pytest.raises(ImageValidationError, match="maximum allowed"):
            load_uploaded_image(bomb_png)

    def test_excessive_pixels_between_1x_and_2x_cap_rejected(self) -> None:
        """Images above MAX_IMAGE_PIXELS but below 2x cap are still blocked."""
        # 6,000 x 6,000 = 36 MP (> 25 MP, < 50 MP Pillow warning threshold)
        large_png = _make_png_with_ihdr_dimensions(6_000, 6_000)

        with pytest.raises(ImageValidationError, match="maximum allowed"):
            load_uploaded_image(large_png)

    def test_custom_max_pixels_limit_rejected_before_load(self) -> None:
        """Custom max_pixels rejects images before pixel decoding."""
        png_bytes = _encode_image(size=(20, 20), fmt="PNG")

        with pytest.raises(ImageValidationError, match="20x20"):
            load_uploaded_image(png_bytes, max_pixels=100)

    def test_corrupt_and_non_image_bytes_rejected(self) -> None:
        """Arbitrary non-image bytes raise ImageValidationError."""
        with pytest.raises(ImageValidationError, match="not a valid"):
            load_uploaded_image(b"this is definitely not an image")

    def test_truncated_png_rejected(self) -> None:
        """Truncated PNG data fails gracefully during image.load()."""
        valid_png = _encode_image(size=(64, 64), fmt="PNG")
        truncated = valid_png[: len(valid_png) // 2]

        with pytest.raises(
            ImageValidationError, match="corrupted|not a valid"
        ):
            load_uploaded_image(truncated)

    def test_unsupported_image_format_rejected(self) -> None:
        """Non-JPEG/PNG formats (e.g. BMP) are rejected."""
        bmp_bytes = _encode_image(size=(32, 32), fmt="BMP")

        with pytest.raises(ImageValidationError, match="Unsupported image"):
            load_uploaded_image(bmp_bytes)

    def test_preprocess_image_rejects_excessive_pixels(self) -> None:
        """Direct calls to _preprocess_image enforce MAX_IMAGE_PIXELS."""
        clf = WasteClassifier(model_path="unused.keras", load_on_init=False)

        class _HugeImageStub:
            size = (6_000, 6_000)
            mode = "RGB"

        with pytest.raises(ImageValidationError, match="maximum allowed"):
            clf._preprocess_image(_HugeImageStub())  # type: ignore[arg-type]


class TestSafeModelLoading:
    """Verify Keras safe_mode=True enforcement and model archive safety."""

    def test_load_keras_model_passes_safe_mode_true(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """_load_keras_model passes safe_mode=True to load_model."""
        archive = tmp_path / "safe.keras"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("metadata.json", '{"keras_version": "3.13.2"}')

        captured: dict[str, object] = {}
        sentinel_model = object()

        def _fake_load_model(filepath: str, **kwargs: object) -> object:
            captured["filepath"] = filepath
            captured["kwargs"] = kwargs
            return sentinel_model

        fake_tf = types.ModuleType("tensorflow")
        fake_tf.keras = types.SimpleNamespace(
            models=types.SimpleNamespace(load_model=_fake_load_model)
        )
        monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

        clf = WasteClassifier(model_path=archive)

        assert clf.model is sentinel_model
        assert captured["filepath"] == str(archive)
        assert captured["kwargs"] == {"safe_mode": True}

    def test_bundled_model_contains_no_unsafe_lambda_layers(self) -> None:
        """Bundled .keras archive has no Lambda layers blocking safe_mode."""
        model_path = REPO_ROOT / "model" / "akilli_kutu_model.keras"
        with zipfile.ZipFile(model_path, "r") as zf:
            config = json.loads(zf.read("config.json").decode("utf-8"))

        class_names: set[str] = set()

        def _collect(node: object) -> None:
            if isinstance(node, dict):
                cls_name = node.get("class_name")
                if isinstance(cls_name, str):
                    class_names.add(cls_name)
                for value in node.values():
                    _collect(value)
            elif isinstance(node, list):
                for item in node:
                    _collect(item)

        _collect(config)
        assert "Lambda" not in class_names
