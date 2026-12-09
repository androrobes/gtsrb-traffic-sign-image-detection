"""
Traffic Sign Classification Web Application.

This module provides an interactive Streamlit web interface for classifying
traffic sign images into 43 German Traffic Sign Recognition Benchmark (GTSRB)
categories using a trained Convolutional Neural Network (CNN).

Software Design Principles Applied:
    - Separation of Concerns: Configuration, model management, input validation,
      image preprocessing/inference, and UI rendering are decoupled into
      single-responsibility functions.
    - Defensive Programming: Comprehensive validation handles missing model
      files, oversized uploads, corrupted image headers, and low-confidence
      out-of-distribution inputs.
    - Resource Caching: Uses `@st.cache_resource` to load the TensorFlow/Keras
      model once into memory across interactive user sessions.
"""

from dataclasses import dataclass
from io import BytesIO
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
import cv2

# ============================================================================
# APPLICATION CONFIGURATION & CONSTANTS
# ============================================================================
APP_TITLE: str = "Traffic Sign Classification"
MODEL_PATH: str = "traffic_sign_detection_model.keras"
MAX_FILE_SIZE_MB: int = 20
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
MIN_IMAGE_DIMENSION: int = 16
ALLOWED_EXTENSIONS: List[str] = ["jpg", "jpeg", "png"]
DEFAULT_IMG_SIZE: Tuple[int, int] = (32, 32)

# Mapping of model output class indices (0-42) to human-readable GTSRB labels
CLASS_NAMES: Dict[int, str] = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing veh over 3.5 tons",
    11: "Right-of-way at intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Veh > 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End speed + passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End no passing veh > 3.5 tons",
}

# Interactive confidence threshold presets for false-positive control
THRESHOLD_PRESETS: Dict[str, float] = {
    "Permissive": 0.70,
    "Balanced": 0.85,
    "Strict": 0.92,
    "Ultra-Strict": 0.98,
}


@dataclass(frozen=True)
class PredictionResult:
    """Immutable data container holding structured inference results."""

    top_class_index: int
    top_class_name: str
    top_confidence: float
    top_k_predictions: List[Tuple[str, float]]


# ============================================================================
# MODEL LOADING & INFERENCE ENGINE
# ============================================================================
@st.cache_resource(show_spinner=False)
def load_classification_model(model_path: str):
    """Load and cache the trained Keras CNN model from disk.

    Args:
        model_path: Relative or absolute file path to the `.keras` model file.

    Returns:
        A loaded `tf.keras.Model` instance ready for inference.

    Raises:
        FileNotFoundError: If the model artifact does not exist at `model_path`.
        RuntimeError: If TensorFlow fails to deserialize the model file.
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Could not locate model file at: '{os.path.abspath(model_path)}'"
        )

    try:
        import tensorflow as tf

        return tf.keras.models.load_model(model_path)
    except Exception as exc:
        raise RuntimeError(f"Model deserialization failed: {exc}") from exc


def get_model_input_size(model) -> Tuple[int, int]:
    """Extract expected (width, height) spatial dimensions from the model.

    Args:
        model: Loaded Keras model with a 4D input tensor `(batch, H, W, C)`.

    Returns:
        Tuple of `(width, height)` as integers.
    """
    input_shape = getattr(model, "input_shape", None)
    if input_shape and len(input_shape) == 4 and input_shape[1] and input_shape[2]:
        return (int(input_shape[2]), int(input_shape[1]))
    return DEFAULT_IMG_SIZE


def predict_traffic_sign(
    model, image: Image.Image, target_size: Tuple[int, int], top_k: int = 3
) -> PredictionResult:
    """Preprocess an RGB image and execute forward-pass CNN classification.

    Preprocessing steps mirror the training pipeline:
        1. Convert RGB image to CIELAB color space and apply CLAHE
           (`clipLimit=2.0`, `tileGridSize=(4, 4)`) to the Lightness (L) channel.
        2. Resize image to `target_size` using area interpolation (`cv2.INTER_AREA`).
        3. Convert pixel intensities to `float32` and normalize to `[0.0, 1.0]`.
        4. Expand dimensions to create a batch tensor of shape `(1, H, W, 3)`.

    Args:
        model: Loaded Keras classification model.
        image: Validated `PIL.Image.Image` object in RGB mode.
        target_size: Expected `(width, height)` input dimensions of the CNN.
        top_k: Number of highest-probability classes to return.

    Returns:
        A `PredictionResult` containing the primary prediction and top-k breakdown.
    """
    # 1. Apply CLAHE contrast enhancement on the Lightness (L) channel
    rgb_array = np.asarray(image, dtype=np.uint8)
    lab_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_image)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    rgb_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)

    # 2. Resize using INTER_AREA to match training interpolation
    resized_array = cv2.resize(rgb_enhanced, target_size, interpolation=cv2.INTER_AREA)

    # 3. Normalize pixel intensities to [0.0, 1.0] and expand batch dimension
    normalized_array = resized_array.astype(np.float32) / 255.0
    batch_tensor = np.expand_dims(normalized_array, axis=0)

    probabilities = model.predict(batch_tensor, verbose=0)[0]

    # Identify top-k predictions in descending order of confidence
    top_indices = np.argsort(probabilities)[::-1][:top_k]
    top_k_list: List[Tuple[str, float]] = [
        (CLASS_NAMES.get(int(idx), f"Unknown Class ({idx})"), float(probabilities[idx]))
        for idx in top_indices
    ]

    best_idx = int(top_indices[0])
    best_name, best_conf = top_k_list[0]

    return PredictionResult(
        top_class_index=best_idx,
        top_class_name=best_name,
        top_confidence=best_conf,
        top_k_predictions=top_k_list,
    )


# ============================================================================
# INPUT DATA VALIDATION
# ============================================================================
def validate_and_decode_image(uploaded_file) -> Image.Image:
    """Validate an uploaded file and safely decode it into an RGB PIL Image.

    Performs multi-stage input validation:
        1. Ensures file payload is non-empty and within `MAX_FILE_SIZE_BYTES`.
        2. Verifies binary image header integrity via `Image.verify()`.
        3. Enforces minimum spatial dimensions (`>= MIN_IMAGE_DIMENSION`).
        4. Standardizes color channels to 3-channel `RGB` (handling RGBA/Grayscale).

    Args:
        uploaded_file: Streamlit `UploadedFile` buffer object.

    Returns:
        Validated `PIL.Image.Image` converted to `"RGB"`.

    Raises:
        ValueError: If any validation rule fails or the image is corrupted.
    """
    raw_bytes = uploaded_file.getvalue()

    if not raw_bytes:
        raise ValueError("The uploaded file is empty (0 bytes). Please upload a valid image.")

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        size_mb = len(raw_bytes) / (1024 * 1024)
        raise ValueError(
            f"File size ({size_mb:.2f} MB) exceeds the {MAX_FILE_SIZE_MB} MB limit."
        )

    # Stage 1 & 2: Verify image file structure without full pixel decoding
    try:
        with Image.open(BytesIO(raw_bytes)) as img_check:
            img_check.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG image."
        ) from exc

    # Stage 3 & 4: Re-open stream to decode pixels and inspect dimensions
    try:
        image = Image.open(BytesIO(raw_bytes))
        width, height = image.size
        if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
            raise ValueError(
                f"Image resolution ({width}x{height}px) is too small. "
                f"Minimum required size is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}px."
            )
        return image.convert("RGB")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unable to process image pixels: {exc}") from exc


# ============================================================================
# USER INTERFACE RENDERING
# ============================================================================
def render_settings_panel() -> Tuple[float, int]:
    """Render collapsible interactive controls for sensitivity and preview size.

    Returns:
        Tuple of `(confidence_threshold, display_width_px)`.
    """
    with st.expander("⚙️ Interactive Settings", expanded=False):
        selected_preset = st.select_slider(
            "Detection Sensitivity",
            options=list(THRESHOLD_PRESETS.keys()),
            value="Balanced",
            help=(
                "• Permissive (70%): Accepts blurry or angled signs; higher false-positive risk.\n\n"
                "• Balanced (85%): Recommended balance between recall and precision.\n\n"
                "• Strict (92%): Requires high model certainty.\n\n"
                "• Ultra-Strict (98%): Accepts only crisp, front-facing traffic signs."
            ),
        )
        confidence_threshold = THRESHOLD_PRESETS[selected_preset]

        display_width = st.slider(
            "Preview Image Width (px)",
            min_value=100,
            max_value=400,
            value=250,
            step=25,
            help="Adjusts on-screen preview dimensions only; does not alter model input resolution.",
        )

    return confidence_threshold, display_width


def render_prediction_output(
    result: PredictionResult, confidence_threshold: float
) -> None:
    """Display classification results and confidence diagnostics to the user.

    Args:
        result: Structured `PredictionResult` from inference.
        confidence_threshold: Minimum probability required to accept a prediction.
    """
    if result.top_confidence < confidence_threshold:
        st.warning(
            f"**No recognized traffic sign detected** "
            f"(Top confidence: {result.top_confidence:.2%}, Required: {confidence_threshold:.0%})\n\n"
            "**Possible reasons:**\n"
            "- The image does not contain a traffic sign.\n"
            "- The sign is not tightly framed (excessive background clutter around the sign).\n"
            "- The sign is heavily blurred, occluded, angled, or poorly lit.\n"
            "- The sign category is outside the 43 GTSRB classes supported by the model."
        )
    else:
        st.success(
            f"**Traffic Sign Detected:** {result.top_class_name} "
            f"(Confidence: {result.top_confidence:.2%})"
        )

    with st.expander("View Top-3 Class Probabilities"):
        for rank, (label, prob) in enumerate(result.top_k_predictions, start=1):
            st.write(f"**{rank}. {label}** — `{prob:.2%}`")
            st.progress(min(max(prob, 0.0), 1.0))


def main() -> None:
    """Main entry point orchestrating the interactive Streamlit application."""
    st.set_page_config(page_title=APP_TITLE, page_icon="🚦", layout="centered")
    st.title(f"🚦 {APP_TITLE}")
    st.caption(
        "Upload a traffic sign image (JPG, JPEG, or PNG) and adjust detection sensitivity "
        "to classify across 43 standard traffic sign categories."
    )

    confidence_threshold, display_width = render_settings_panel()

    # Load model with clear startup feedback and graceful failure handling
    startup_banner = st.empty()
    script_name = os.path.basename(__file__)
    try:
        with startup_banner.container():
            with st.spinner("Initializing AI classification engine..."):
                model = load_classification_model(MODEL_PATH)
                target_img_size = get_model_input_size(model)
        startup_banner.empty()
    except FileNotFoundError as exc:
        startup_banner.empty()
        st.error(
            f"**Model File Not Found**\n\n{exc}\n\n"
            f"**How to fix:** Place `{MODEL_PATH}` in the same directory as `{script_name}`."
        )
        st.stop()
    except RuntimeError as exc:
        startup_banner.empty()
        st.error(f"**Model Initialization Error**\n\n{exc}")
        st.stop()

    # Interactive file upload widget (enforces 20 MB limit in UI and backend)
    uploaded_file = st.file_uploader(
        "Select a traffic sign image to classify:",
        type=ALLOWED_EXTENSIONS,
        max_upload_size=MAX_FILE_SIZE_MB,
        help=(
            f"• Inputs are expected to be pre-framed around the traffic sign. \n\n"
            f"• Supported formats: {', '.join(ext.upper() for ext in ALLOWED_EXTENSIONS)}. \n\n"
            f"• Max size: {MAX_FILE_SIZE_MB} MB."
        ),
    )

    if uploaded_file is not None:
        try:
            validated_image = validate_and_decode_image(uploaded_file)
        except ValueError as validation_error:
            st.error(f"**Input Validation Error:** {validation_error}")
            st.stop()

        col_img, col_meta = st.columns([2, 1])
        with col_img:
            st.image(
                validated_image,
                caption=f"Uploaded: {uploaded_file.name}",
                width=display_width,
            )
        with col_meta:
            st.markdown("**Validated Image Metadata**")
            st.write(f"- **Filename:** `{uploaded_file.name}`")
            st.write(f"- **Original Size:** `{validated_image.width} × {validated_image.height} px`")
            st.write(f"- **Model Input Size:** `{target_img_size[0]} × {target_img_size[1]} px`")
            st.write(f"- **Active Threshold:** `{confidence_threshold:.0%}`")

        with st.spinner("Running CNN inference..."):
            prediction_result = predict_traffic_sign(
                model=model,
                image=validated_image,
                target_size=target_img_size,
                top_k=3,
            )

        render_prediction_output(prediction_result, confidence_threshold)


if __name__ == "__main__":
    main()
