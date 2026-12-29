"""Real-World vs 32x32 CIFAR-10 Tester (Streamlit app for Project A).

Run from the project folder:
    streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Real-World vs 32×32 tester",
    page_icon=":material/image_search:",
    layout="wide",
)

CLASS_NAMES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck",
]

BASE_DIR = Path(__file__).resolve().parent
SEARCH_DIRS = [
    BASE_DIR / "Models",
    BASE_DIR / "models",
    BASE_DIR / "Notebook",
    BASE_DIR,
]
PLOTS_DIRS = [
    BASE_DIR / "Notebook" / "plots",
    BASE_DIR / "plots",
]

CNN_FILENAME = "model_cnn_cifar10.h5"
MNV2_FILENAME = "model_mobilenetv2_ft.h5"


def find_file(filename: str, dirs: list[Path]) -> Path | None:
    """Return the first existing path matching filename across candidate folders."""
    for directory in dirs:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


@st.cache_resource(show_spinner="Loading Keras model...")
def load_keras_model(model_path: str):
    """Load a saved .h5 model with compile=False (cached across reruns)."""
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


def has_to_minus_one_rescaling(model) -> bool:
    """Detect whether a [0, 1] -> [-1, 1] Rescaling layer is already baked inside the model."""
    for layer in model.layers:
        if layer.__class__.__name__ == "Rescaling":
            cfg = layer.get_config()
            if np.isclose(cfg.get("scale", 1.0), 2.0) and np.isclose(cfg.get("offset", 0.0), -1.0):
                return True
    return False


@st.cache_data(show_spinner="Loading CIFAR-10 test samples...")
def load_cifar10_test() -> tuple[np.ndarray, np.ndarray]:
    """Load the CIFAR-10 test split once for quick in-app testing."""
    import tensorflow as tf

    _, (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    return x_test, y_test.flatten()


def prepare_image(img: Image.Image, size: int, center_crop: bool) -> Image.Image:
    """Resize a PIL RGB image to (size, size), optionally center-cropping to preserve aspect ratio."""
    if center_crop:
        return ImageOps.fit(img, (size, size), method=Image.Resampling.LANCZOS)
    return img.resize((size, size), resample=Image.Resampling.LANCZOS)


def to_model_batch(img: Image.Image, expects_minus_one: bool) -> np.ndarray:
    """Convert an RGB PIL image into a float32 batch tensor expected by the model."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if expects_minus_one:
        arr = (arr * 2.0) - 1.0
    return np.expand_dims(arr, axis=0)


def predict_probs(model, img: Image.Image, expect_internal_rescale: bool) -> np.ndarray:
    """Run inference and return a 10-element probability vector."""
    is_mobilenet_family = (model.input_shape[1] or 0) >= 96
    needs_manual_minus_one = is_mobilenet_family and not expect_internal_rescale
    batch = to_model_batch(img, expects_minus_one=needs_manual_minus_one)
    return np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float32)


def make_top_k_chart(probs: np.ndarray, top_k: int, color_hex: str) -> alt.Chart:
    """Create a horizontal Altair bar chart of the top-K predicted classes."""
    order = np.argsort(probs)[::-1][:top_k]
    df = pd.DataFrame(
        {
            "Class": [CLASS_NAMES[i] for i in order],
            "Probability": [float(probs[i]) for i in order],
        }
    )
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4, color=color_hex)
        .encode(
            x=alt.X(
                "Probability:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", title=None),
            ),
            y=alt.Y("Class:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("Class:N"),
                alt.Tooltip("Probability:Q", format=".1%"),
            ],
        )
        .properties(height=max(130, 32 * top_k))
    )


def confidence_badge(conf: float) -> str:
    """Return a concise Streamlit inline badge for prediction confidence."""
    if conf >= 0.75:
        return ":green-badge[High confidence]"
    if conf >= 0.45:
        return ":orange-badge[Uncertain]"
    return ":red-badge[Low confidence]"


def render_prediction_card(
    title: str,
    subtitle: str,
    probs: np.ndarray,
    top_k: int,
    color_hex: str,
    reference_conf: float | None = None,
    reference_idx: int | None = None,
):
    """Render one model result card with metric, status badges, and Top-K chart."""
    top_idx = int(np.argmax(probs))
    top_label = CLASS_NAMES[top_idx]
    top_conf = float(probs[top_idx])

    with st.container(border=True):
        st.subheader(title)
        st.caption(subtitle)

        delta_str = None
        if reference_conf is not None:
            delta_val = (top_conf - reference_conf) * 100
            delta_str = f"{delta_val:+.1f} pp vs CNN"

        st.metric(
            label="Top prediction",
            value=top_label,
            delta=delta_str,
        )
        st.metric(label="Confidence", value=f"{top_conf * 100:.1f}%")

        badges = confidence_badge(top_conf)
        if reference_idx is not None:
            if top_idx == reference_idx:
                badges += " :green-badge[Matches CNN]"
            else:
                badges += " :orange-badge[Differs from CNN]"
        st.markdown(badges)

        st.altair_chart(
            make_top_k_chart(probs, top_k=top_k, color_hex=color_hex),
            width="stretch",
        )


def build_insight_message(
    probs_cnn: np.ndarray,
    probs_mnv_96: np.ndarray,
    probs_mnv_32: np.ndarray | None,
) -> tuple[str, str]:
    """Generate a plain-English takeaway explaining what happened on this image."""
    idx_cnn = int(np.argmax(probs_cnn))
    idx_96 = int(np.argmax(probs_mnv_96))
    conf_cnn = float(probs_cnn[idx_cnn])
    conf_96 = float(probs_mnv_96[idx_96])

    if max(conf_cnn, conf_96) < 0.45:
        return (
            "warning",
            "Both models show low confidence (< 45%). This photo may be cluttered, heavily cropped, or outside the 10 CIFAR-10 classes (Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck).",
        )

    if idx_cnn == idx_96:
        if probs_mnv_32 is not None:
            idx_32 = int(np.argmax(probs_mnv_32))
            if idx_32 == idx_96:
                return (
                    "success",
                    f"All three views agree on **{CLASS_NAMES[idx_96]}**. Even after discarding pixels down to 32×32, the core shape and colour stayed separable.",
                )
        return (
            "success",
            f"Both models agree on **{CLASS_NAMES[idx_96]}** — Custom CNN (32×32): {conf_cnn:.1%} vs MobileNetV2 (96×96): {conf_96:.1%}.",
        )

    if probs_mnv_32 is not None:
        idx_32 = int(np.argmax(probs_mnv_32))
        if idx_32 == idx_96:
            return (
                "info",
                f"**Transfer learning made the difference:** even when MobileNetV2 received the exact same blurry 32×32 image (upscaled to 96×96), it still predicted **{CLASS_NAMES[idx_96]}**, whereas the scratch CNN predicted **{CLASS_NAMES[idx_cnn]}**.",
            )
        return (
            "info",
            f"**Resolution mattered too:** at 96×96 MobileNetV2 predicted **{CLASS_NAMES[idx_96]}** ({conf_96:.1%}), but when starved to 32×32 it flipped to **{CLASS_NAMES[idx_32]}** — showing how losing 9× pixel detail confuses fine features.",
        )

    return (
        "info",
        f"Models disagree: Custom CNN (32×32) predicted **{CLASS_NAMES[idx_cnn]}** ({conf_cnn:.1%}), while MobileNetV2 (96×96) predicted **{CLASS_NAMES[idx_96]}** ({conf_96:.1%}).",
    )


if "sample_idx" not in st.session_state:
    st.session_state.sample_idx = 0
if "sample_class" not in st.session_state:
    st.session_state.sample_class = "Cat"

st.title("Real-world vs 32×32 tester", icon=":material/image_search:")
st.caption(
    "Compare a custom CIFAR-10 CNN trained from scratch (32×32) against fine-tuned "
    "MobileNetV2 (96×96) to see how resolution loss and transfer learning change predictions."
)

cnn_path = find_file(CNN_FILENAME, SEARCH_DIRS)
mnv2_path = find_file(MNV2_FILENAME, SEARCH_DIRS)

with st.sidebar:
    st.header("Controls", icon=":material/tune:")

    source = st.segmented_control(
        "Image source",
        options=["Upload photo", "Camera snapshot", "CIFAR-10 sample"],
        default="Upload photo",
        key="input_source",
    )
    if source is None:
        source = "Upload photo"

    center_crop = st.toggle(
        "Center-crop to square",
        value=True,
        help="Preserves aspect ratio instead of squishing rectangular photos into a square.",
    )
    test_degraded_mnv = st.toggle(
        "Test 32×32 image on MobileNetV2",
        value=True,
        help="Isolates transfer learning from resolution by feeding the exact 32×32 info to MobileNetV2.",
    )
    top_k = st.slider("Top-K classes in charts", min_value=3, max_value=10, value=5)

    with st.container(border=True):
        st.markdown("**Detected model files**")
        if cnn_path:
            st.caption(f":material/check_circle: CNN: `{cnn_path.parent.name}/{cnn_path.name}`")
        else:
            st.caption(f":material/error: Missing `{CNN_FILENAME}`")
        if mnv2_path:
            st.caption(f":material/check_circle: MobileNetV2: `{mnv2_path.parent.name}/{mnv2_path.name}`")
        else:
            st.caption(f":material/error: Missing `{MNV2_FILENAME}`")

    st.caption("Classes: " + ", ".join(CLASS_NAMES))

if cnn_path is None or mnv2_path is None:
    st.error(
        "Could not locate both `.h5` model files. Place `model_cnn_cifar10.h5` and "
        "`model_mobilenetv2_ft.h5` inside `Models/` or `Notebook/` next to `app.py`.",
        icon=":material/error:",
    )
    st.stop()

raw_image: Image.Image | None = None
true_label: str | None = None

if source == "Upload photo":
    uploaded = st.file_uploader(
        "Upload a photo (JPG, PNG, or WebP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="photo_uploader",
    )
    if uploaded is not None:
        raw_image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")

elif source == "Camera snapshot":
    snap = st.camera_input("Take a photo", key="cam_input")
    if snap is not None:
        raw_image = ImageOps.exif_transpose(Image.open(snap)).convert("RGB")

elif source == "CIFAR-10 sample":
    x_test, y_test = load_cifar10_test()
    with st.container(horizontal=True, vertical_alignment="bottom"):
        chosen_class = st.selectbox(
            "Filter by true class",
            options=CLASS_NAMES,
            key="sample_class",
        )
        cls_id = CLASS_NAMES.index(chosen_class)
        cls_indices = np.where(y_test == cls_id)[0]
        if st.button("Pick another sample", icon=":material/shuffle:"):
            st.session_state.sample_idx = int(np.random.choice(cls_indices))

    if st.session_state.sample_idx not in cls_indices:
        st.session_state.sample_idx = int(cls_indices[0])

    sample_arr = x_test[st.session_state.sample_idx]
    raw_image = Image.fromarray(sample_arr, mode="RGB")
    true_label = chosen_class

cnn_model = load_keras_model(str(cnn_path))
mnv2_model = load_keras_model(str(mnv2_path))
mnv2_has_rescale = has_to_minus_one_rescaling(mnv2_model)

with st.sidebar:
    with st.expander("Model specs", icon=":material/memory:"):
        st.caption(
            f"**Custom CNN**\n"
            f"- Input: `{cnn_model.input_shape}`\n"
            f"- Params: `{cnn_model.count_params():,}`"
        )
        st.caption(
            f"**MobileNetV2 FT**\n"
            f"- Input: `{mnv2_model.input_shape}`\n"
            f"- Params: `{mnv2_model.count_params():,}`\n"
            f"- Internal `[-1, 1]` rescaling: `{mnv2_has_rescale}`"
        )

if raw_image is None:
    st.info(
        "Upload a photo, snap one with your webcam, or switch to **CIFAR-10 sample** "
        "to compare how both models react to real-world vs 32×32 resolution.",
        icon=":material/upload:",
    )
else:
    orig_w, orig_h = raw_image.size
    img_32 = prepare_image(raw_image, size=32, center_crop=center_crop)
    img_96 = prepare_image(raw_image, size=96, center_crop=center_crop)
    img_32_to_96 = img_32.resize((96, 96), resample=Image.Resampling.BILINEAR)

    preview_32 = img_32.resize((320, 320), resample=Image.Resampling.NEAREST)
    preview_96 = img_96.resize((320, 320), resample=Image.Resampling.NEAREST)
    preview_orig = prepare_image(raw_image, size=320, center_crop=center_crop)

    orig_pixels = orig_w * orig_h
    kept_32_pct = min(100.0, (32 * 32) / max(1, orig_pixels) * 100)
    kept_96_pct = min(100.0, (96 * 96) / max(1, orig_pixels) * 100)

    st.subheader("What each model actually sees", icon=":material/visibility:")
    if true_label is not None:
        st.caption(f"Ground truth label (CIFAR-10 test sample #{st.session_state.sample_idx}): **{true_label}**")

    v1, v2, v3 = st.columns(3)
    with v1:
        with st.container(border=True):
            st.image(preview_orig, width="stretch")
            st.markdown(f"**Original image** — `{orig_w} × {orig_h} px`")
            st.caption(f"{orig_pixels:,} total pixels (100%)")
    with v2:
        with st.container(border=True):
            st.image(preview_32, width="stretch")
            st.markdown("**Custom CNN input** — `32 × 32 px`")
            st.caption(f"1,024 pixels ({kept_32_pct:.2f}% of original)")
    with v3:
        with st.container(border=True):
            st.image(preview_96, width="stretch")
            st.markdown("**MobileNetV2 input** — `96 × 96 px`")
            st.caption(f"9,216 pixels ({kept_96_pct:.2f}% of original · 9× more than 32×32)")

    with st.spinner("Running predictions..."):
        probs_cnn = predict_probs(cnn_model, img_32, expect_internal_rescale=False)
        probs_mnv_96 = predict_probs(mnv2_model, img_96, expect_internal_rescale=mnv2_has_rescale)
        probs_mnv_32 = (
            predict_probs(mnv2_model, img_32_to_96, expect_internal_rescale=mnv2_has_rescale)
            if test_degraded_mnv
            else None
        )

    msg_level, msg_text = build_insight_message(probs_cnn, probs_mnv_96, probs_mnv_32)
    if msg_level == "success":
        st.success(msg_text, icon=":material/check_circle:")
    elif msg_level == "warning":
        st.warning(msg_text, icon=":material/warning:")
    else:
        st.info(msg_text, icon=":material/lightbulb:")

    st.subheader("Prediction comparison", icon=":material/compare:")
    cnn_top_idx = int(np.argmax(probs_cnn))
    cnn_top_conf = float(probs_cnn[cnn_top_idx])

    if test_degraded_mnv and probs_mnv_32 is not None:
        c1, c2, c3 = st.columns(3)
        with c1:
            render_prediction_card(
                "Custom CNN (scratch)",
                "Sees 32×32 px",
                probs_cnn,
                top_k=top_k,
                color_hex="#d64545",
            )
        with c2:
            render_prediction_card(
                "MobileNetV2 FT (96×96)",
                "Sees crisp 96×96 px",
                probs_mnv_96,
                top_k=top_k,
                color_hex="#2563eb",
                reference_conf=cnn_top_conf,
                reference_idx=cnn_top_idx,
            )
        with c3:
            render_prediction_card(
                "MobileNetV2 FT (32→96)",
                "Same 32×32 detail, upscaled",
                probs_mnv_32,
                top_k=top_k,
                color_hex="#0d9488",
                reference_conf=cnn_top_conf,
                reference_idx=cnn_top_idx,
            )
    else:
        c1, c2 = st.columns(2)
        with c1:
            render_prediction_card(
                "Custom CNN (scratch)",
                "Sees 32×32 px",
                probs_cnn,
                top_k=top_k,
                color_hex="#d64545",
            )
        with c2:
            render_prediction_card(
                "MobileNetV2 FT (96×96)",
                "Sees crisp 96×96 px",
                probs_mnv_96,
                top_k=top_k,
                color_hex="#2563eb",
                reference_conf=cnn_top_conf,
                reference_idx=cnn_top_idx,
            )

    exp_all = st.expander(
        "All 10 class probabilities",
        icon=":material/table_chart:",
        on_change="rerun",
    )
    if exp_all.open:
        with exp_all:
            table_data = {
                "Class": CLASS_NAMES,
                "Custom CNN (32×32)": [float(p) for p in probs_cnn],
                "MobileNetV2 (96×96)": [float(p) for p in probs_mnv_96],
            }
            col_config = {
                "Custom CNN (32×32)": st.column_config.ProgressColumn(
                    "Custom CNN (32×32)", min_value=0.0, max_value=1.0, format="percent"
                ),
                "MobileNetV2 (96×96)": st.column_config.ProgressColumn(
                    "MobileNetV2 (96×96)", min_value=0.0, max_value=1.0, format="percent"
                ),
            }
            if test_degraded_mnv and probs_mnv_32 is not None:
                table_data["MobileNetV2 (32→96)"] = [float(p) for p in probs_mnv_32]
                col_config["MobileNetV2 (32→96)"] = st.column_config.ProgressColumn(
                    "MobileNetV2 (32→96)", min_value=0.0, max_value=1.0, format="percent"
                )

            df_probs = pd.DataFrame(table_data).sort_values(
                by="MobileNetV2 (96×96)", ascending=False
            )
            st.dataframe(
                df_probs,
                hide_index=True,
                width="stretch",
                column_config=col_config,
            )

            melted = df_probs.melt(
                id_vars="Class", var_name="Model", value_name="Probability"
            )
            grouped_chart = (
                alt.Chart(melted)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Class:N", sort=CLASS_NAMES, title=None),
                    xOffset="Model:N",
                    y=alt.Y(
                        "Probability:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%", title=None),
                    ),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(
                            domain=[
                                "Custom CNN (32×32)",
                                "MobileNetV2 (96×96)",
                                "MobileNetV2 (32→96)",
                            ],
                            range=["#d64545", "#2563eb", "#0d9488"],
                        ),
                    ),
                    tooltip=[
                        "Class:N",
                        "Model:N",
                        alt.Tooltip("Probability:Q", format=".1%"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(grouped_chart, width="stretch")

cm_plot = find_file("a4_confusion_matrix.png", PLOTS_DIRS)
tl_plot = find_file("a6_transfer_learning_curves.png", PLOTS_DIRS)
if cm_plot or tl_plot:
    exp_plots = st.expander(
        "Saved training & evaluation plots",
        icon=":material/analytics:",
        on_change="rerun",
    )
    if exp_plots.open:
        with exp_plots:
            p1, p2 = st.columns(2)
            with p1:
                if cm_plot:
                    st.image(str(cm_plot), caption="Custom CNN confusion matrix", width="stretch")
            with p2:
                if tl_plot:
                    st.image(
                        str(tl_plot),
                        caption="MobileNetV2 feature extraction → fine-tuning",
                        width="stretch",
                    )