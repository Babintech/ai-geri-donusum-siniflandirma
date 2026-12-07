"""Local Streamlit web interface for AI-based waste classification.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.inference.classifier import (
    DEFAULT_CLASS_NAMES,
    ImageValidationError,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    WasteClassifier,
    load_uploaded_image,
    resolve_model_path,
)

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = resolve_model_path(base_dir=APP_DIR)
CLASSES = list(DEFAULT_CLASS_NAMES)
TARGET_SIZE = (224, 224)


@st.cache_resource
def load_cached_classifier(model_path: str) -> WasteClassifier:
    """Initialize and cache ``WasteClassifier`` across Streamlit reruns."""
    return WasteClassifier(
        model_path=model_path,
        class_names=CLASSES,
        target_size=TARGET_SIZE,
    )


def main() -> None:
    """Render the local Streamlit waste classification interface."""
    st.set_page_config(
        page_title="Smart Bin — AI Waste Classification",
        page_icon="♻️",
        layout="centered",
    )

    st.title("♻️ Smart Bin — AI Waste Classification")
    st.markdown(
        "Classify an uploaded waste photo into one of six categories "
        "using a locally hosted **MobileNetV2** model."
    )
    st.caption(
        "Note: The model was trained on objects against a black background "
        "under controlled lighting. Best results are achieved with single "
        "items on a dark surface."
    )
    st.divider()

    model_path = resolve_model_path(base_dir=APP_DIR)
    if not model_path.is_file():
        st.error(f"Model file not found at `{model_path}`.")
        st.info(
            "Place `akilli_kutu_model.keras` in the `model/` directory "
            "(or set the `WASTE_MODEL_PATH` environment variable) and "
            "restart the app."
        )
        return

    try:
        classifier = load_cached_classifier(str(model_path))
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.info(
            "Verify that runtime dependencies are installed "
            "(`pip install -r requirements.txt`) and that "
            "`model/akilli_kutu_model.keras` is not corrupted."
        )
        return

    uploaded_file = st.file_uploader(
        "Upload a waste image (JPG, JPEG, or PNG)",
        type=["jpg", "jpeg", "png"],
        help="Maximum file size: 10 MB; maximum resolution: 25 MP.",
    )

    if uploaded_file is None:
        return

    try:
        image = load_uploaded_image(
            uploaded_file,
            max_bytes=MAX_UPLOAD_BYTES,
            max_pixels=MAX_IMAGE_PIXELS,
        )
    except (
        ImageValidationError,
        Image.DecompressionBombError,
        UnidentifiedImageError,
        OSError,
    ) as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        return

    col1, col2 = st.columns(2)
    with col1:
        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True,
        )

    with col2:
        st.subheader("Prediction")
        with st.spinner("Running inference..."):
            try:
                probabilities = classifier.predict_proba(image)
                prediction = max(
                    probabilities, key=probabilities.__getitem__
                )
                confidence = probabilities[prediction]
            except Exception as exc:
                st.error(f"Inference failed: {exc}")
                return

        st.success(f"**Predicted class:** {prediction}")
        st.metric(label="Confidence", value=f"{confidence:.2f}%")
        st.info(f"Recommended bin: **{prediction}**")

        with st.expander("All class scores"):
            sorted_scores = sorted(
                probabilities.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            for label, score in sorted_scores:
                st.write(f"- **{label}:** {score:.2f}%")


if __name__ == "__main__":
    main()
