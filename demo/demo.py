"""Streamlit demo: classify a clothing image with a selected checkpoint.

Run from the repository root:
    streamlit run demo/demo.py           # or: ... -- --registry <evaluation_registry.json>

Place the model repository or a model ZIP in "all models". The demo prepares
the registry automatically on first start (scripts/prepare_models.py).

The registry is the same JSON used by scripts.evaluate_models. The default model
is the main experiment with the highest *validation* Macro-F1; test results are
never used to choose it. Every model receives the same preprocessing as in
training and evaluation: preprocess_images(image, model_name).
"""
import argparse
import base64
import html
import hashlib
import io
import logging
import os
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Clothing Classifier · Fashion-MNIST",
    page_icon="🧥",
    layout="wide",
    initial_sidebar_state="collapsed",
)
startup_status = st.empty()
if not st.session_state.get("startup_complete", False):
    startup_status.markdown(
        """
        <style>
        .startup-loading { display: flex; align-items: center; gap: 0.8rem;
            padding: 1rem; color: #ECEFF4; }
        .startup-ring { width: 1.5rem; height: 1.5rem; flex: none;
            border: 3px solid #465063; border-top-color: #8FB0D6;
            border-radius: 50%; animation: startup-spin 0.8s linear infinite; }
        @keyframes startup-spin { to { transform: rotate(360deg); } }
        @media (prefers-reduced-motion: reduce) {
            .startup-ring { animation: none; }
        }
        </style>
        <div class="startup-loading" role="status" aria-live="polite">
            <span class="startup-ring" aria-hidden="true"></span>
            <span>Starting Clothing Classifier. Loading TensorFlow and preparing the application...</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Configure TensorFlow before importing the project modules that load it.
# Keep explicit user settings and TensorFlow error messages intact.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


class _ResetDefaultGraphWarningFilter(logging.Filter):
    """Hide a known Keras compatibility warning while preserving other warnings."""

    def filter(self, record):
        return "The name tf.reset_default_graph is deprecated" not in record.getMessage()


tf_logger = logging.getLogger("tensorflow")
if not any(getattr(item, "name", "") == "keras_reset_default_graph_warning" for item in tf_logger.filters):
    tf_logger.addFilter(_ResetDefaultGraphWarningFilter("keras_reset_default_graph_warning"))

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from scripts.prepare_models import MODELS_DIR, prepare as prepare_models
from src.demo_input import demo_candidates, prepare_upload, ranked_scores
from src.evaluate import load_checkpoint, load_split, resolve_registry
from src.preprocessing import preprocess_images
from src.shared_data import CLASS_NAMES, SHAPES

ALL_MODELS_REGISTRY = MODELS_DIR / "registry.json"  # written by scripts.prepare_models
SUPPORTED_UPLOAD_TYPES = ["png", "jpg", "jpeg", "jfif", "jpe", "webp", "bmp"]

MODEL_LABELS = {
    "E01": "Standard CNN",
    "E02": "Separable CNN",
    "E03": "MobileNetV2 · Frozen",
    "E04": "MobileNetV2 · Fine-tuned",
    "E05": "EfficientNetB0 · Frozen",
    "E06": "EfficientNetB0 · Fine-tuned",
    "E07": "ResNet50 · Frozen",
    "E08": "ResNet50 · Fine-tuned",
}

MODEL_PREPROCESSING_NOTES = {
    "standard_cnn": "Scaled to float32 [0, 1] as single-channel grayscale (28 × 28 × 1).",
    "separable_cnn": "Scaled to float32 [0, 1] as single-channel grayscale (28 × 28 × 1).",
    "mobilenet_v2": "Bilinearly resized to 96 × 96, converted to 3-channel RGB, and scaled to [-1, 1].",
    "efficientnet_b0": "Bilinearly resized to 96 × 96 and converted to 3-channel RGB in [0, 255] (rescaled inside model).",
    "resnet50": "Bilinearly resized to 96 × 96 and converted to 3-channel RGB in [0, 255] (Caffe mean subtraction inside model).",
}

INVERT_OPTIONS = ("auto", "yes", "no")
INVERT_LABELS = {
    "auto": "Auto (invert bright background)",
    "yes": "Yes (always invert)",
    "no": "No (keep polarity)",
}
INVERT_VALUES = {"auto": "auto", "yes": True, "no": False}

ACCENT_STEEL = "#5E85B0"
SURFACE_CARD = "#1F242E"
INK_PRIMARY = "#ECEFF4"
INK_MUTED = "#A8B2C3"
TRACK_DARK = "#282F3D"
BAR_MUTED = "#465063"


def model_display_name(experiment_id: str, meta: dict | None = None) -> str:
    """Format a readable selector label ordered by ID, e.g. 'E04 · MobileNetV2 · Fine-tuned'."""
    base = MODEL_LABELS.get(experiment_id)
    if not base and meta:
        base = meta.get("model", experiment_id)
    return f"{experiment_id} · {base}" if base else experiment_id


def format_shape(shape) -> str:
    """Format a tensor shape tuple/list like (96, 96, 3) as '96 × 96 × 3'."""
    return " × ".join(str(int(dim)) for dim in shape)


def encode_png_data_uri(array: np.ndarray, *, pixel_size: int | None = None) -> str:
    """Encode a grayscale uint8 array into an inline PNG data URI."""
    img = Image.fromarray(np.asarray(array, dtype=np.uint8), mode="L")
    if pixel_size is not None:
        img = img.resize((pixel_size, pixel_size), Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_scores_chart(ranked: list[tuple[str, float]]) -> alt.LayerChart:
    """Create a descending 10-class horizontal bar chart with highlighted top prediction."""
    df = pd.DataFrame(
        {
            "category": [name for name, _ in ranked],
            "score": [float(score) for _, score in ranked],
            "pct_label": [f"{score * 100:.1f}%" for _, score in ranked],
            "rank": list(range(1, len(ranked) + 1)),
            "is_top": [idx == 0 for idx in range(len(ranked))],
            "track": [1.0] * len(ranked),
            "label_x": [1.03] * len(ranked),
        }
    )
    order = df["category"].tolist()
    y_encoding = alt.Y(
        "category:N",
        sort=order,
        axis=alt.Axis(
            title=None,
            labelColor=INK_PRIMARY,
            labelFontSize=12,
            labelFontWeight=500,
            labelPadding=10,
            labelLimit=120,
            ticks=False,
            domain=False,
        ),
    )
    x_scale = alt.Scale(domain=[0.0, 1.24])
    tooltip = [
        alt.Tooltip("rank:Q", title="Rank"),
        alt.Tooltip("category:N", title="Category"),
        alt.Tooltip("score:Q", title="Softmax score", format=".4f"),
        alt.Tooltip("pct_label:N", title="Percentage"),
    ]

    track = (
        alt.Chart(df)
        .mark_bar(color=TRACK_DARK, cornerRadius=3, size=14)
        .encode(
            y=y_encoding,
            x=alt.X("track:Q", scale=x_scale, axis=None),
            tooltip=tooltip,
        )
    )

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=3, size=14)
        .encode(
            y=y_encoding,
            x=alt.X("score:Q", scale=x_scale, axis=None),
            color=alt.condition(
                alt.datum.is_top,
                alt.value(ACCENT_STEEL),
                alt.value(BAR_MUTED),
            ),
            tooltip=tooltip,
        )
    )

    top_label = (
        alt.Chart(df)
        .transform_filter(alt.datum.is_top)
        .mark_text(
            align="left",
            baseline="middle",
            dx=4,
            fontSize=12,
            fontWeight="bold",
            color=INK_PRIMARY,
        )
        .encode(
            y=y_encoding,
            x=alt.X("label_x:Q", scale=x_scale, axis=None),
            text="pct_label:N",
        )
    )

    other_labels = (
        alt.Chart(df)
        .transform_filter(~alt.datum.is_top)
        .mark_text(
            align="left",
            baseline="middle",
            dx=4,
            fontSize=12,
            fontWeight="normal",
            color=INK_MUTED,
        )
        .encode(
            y=y_encoding,
            x=alt.X("label_x:Q", scale=x_scale, axis=None),
            text="pct_label:N",
        )
    )

    return (
        (track + bars + top_label + other_labels)
        .properties(height=272, background="transparent")
        .configure_view(strokeWidth=0, fill="transparent")
        .configure_axis(grid=False)
    )


def inject_styles() -> None:
    """Apply calm, matte dark academic presentation styling and accessible focus states."""
    st.markdown(
        """
        <style>
        .workspace-loading {
            min-height: 180px;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.8rem;
            color: #C5D0DF;
            background: #1E242F;
            border: 1px solid #415168;
            border-radius: 8px;
            padding: 1rem;
        }
        .workspace-loading-ring {
            width: 1.5rem;
            height: 1.5rem;
            flex: none;
            border: 3px solid #465063;
            border-top-color: #8FB0D6;
            border-radius: 50%;
            animation: workspace-spin 0.8s linear infinite;
        }
        @keyframes workspace-spin { to { transform: rotate(360deg); } }
        @media (prefers-reduced-motion: reduce) {
            .workspace-loading-ring { animation: none; }
        }
        [data-testid="stAppViewContainer"] {
            overflow-x: clip;
            background: #171A21 !important;
        }
        [data-testid="stHeader"] {
            background: transparent !important;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 1120px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        /* Matte academic interactive control palette (solid, calm, WCAG AA+) */
        [data-testid="stBaseButton-primary"] {
            background: #486B92 !important;
            border: 1px solid #678BB3 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            letter-spacing: 0.01em;
            box-shadow: none !important;
            transition: background 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stBaseButton-primary"]:hover {
            background: #547BA6 !important;
            border-color: #7FA3CA !important;
        }
        [data-testid="stBaseButton-primary"]:active {
            background: #3D5C7E !important;
        }
        [data-testid="stButton"] [data-testid="stBaseButton-secondary"] {
            background: #2D3B4F !important;
            border: 1px solid #526885 !important;
            color: #E8EEF6 !important;
            font-weight: 600 !important;
            letter-spacing: 0.01em;
            box-shadow: none !important;
            transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
        }
        [data-testid="stButton"] [data-testid="stBaseButton-secondary"]:hover {
            background: #364760 !important;
            border-color: #6B85A8 !important;
            color: #FFFFFF !important;
        }
        [data-testid="stButton"] [data-testid="stBaseButton-secondary"]:active {
            background: #253142 !important;
        }
        /* Matte sage-eucalyptus Upload dropzone and button */
        [data-testid="stFileUploaderDropzone"] {
            background: #1D242C !important;
            border: 1.5px dashed #4E7A78 !important;
            border-radius: 8px !important;
            transition: border-color 0.15s ease, background 0.15s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            background: #212A33 !important;
            border-color: #659996 !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background: #3B6E6B !important;
            border: 1px solid #5B928E !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            box-shadow: none !important;
            transition: background 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background: #46807C !important;
            border-color: #74AEA9 !important;
        }
        /* Matte Model selectbox */
        [data-testid="stSelectbox"] [role="group"] {
            background: #212835 !important;
            border: 1px solid #4A5D78 !important;
            border-radius: 8px !important;
            transition: border-color 0.15s ease, background 0.15s ease;
        }
        [data-testid="stSelectbox"] [role="group"]:hover {
            background: #273040 !important;
            border-color: #667FA1 !important;
        }
        [data-testid="stSelectbox"] [role="group"]:focus-within {
            border-color: #84A3C9 !important;
            box-shadow: 0 0 0 2px rgba(132, 163, 201, 0.22) !important;
        }
        [data-testid="stSelectbox"] [role="group"] button svg {
            color: #8FB0D6 !important;
            fill: #8FB0D6 !important;
        }
        /* Matte Expanders (Image settings, Preprocessing details, Model details) */
        [data-testid="stExpander"] details {
            background: #1E242F !important;
            border: 1px solid #415168 !important;
            border-radius: 8px !important;
            overflow: hidden;
            transition: border-color 0.15s ease, background 0.15s ease;
        }
        [data-testid="stExpander"] details:hover {
            border-color: #5C7291 !important;
        }
        [data-testid="stExpander"] details[open] {
            border-color: #536B8C !important;
            background: #202733 !important;
        }
        [data-testid="stExpander"] summary {
            color: #ECEFF4 !important;
            font-weight: 550 !important;
            transition: background 0.15s ease, color 0.15s ease;
        }
        [data-testid="stExpander"] summary:hover {
            background: #252D3B !important;
            color: #FFFFFF !important;
        }
        [data-testid="stExpander"] summary svg,
        [data-testid="stExpander"] summary [data-testid="stIconMaterial"] {
            color: #8FB0D6 !important;
            fill: #8FB0D6 !important;
        }
        [data-testid="stExpanderDetails"] {
            border-top-color: #333E52 !important;
        }
        /* Matte help tooltip icons */
        [data-testid="stTooltipIcon"] svg {
            stroke: #89A0BD !important;
            transition: stroke 0.15s ease;
        }
        [data-testid="stTooltipIcon"]:hover svg {
            stroke: #B2C6DE !important;
        }
        /* Clean, accessible keyboard focus indicators */
        button:focus-visible,
        [role="combobox"]:focus-visible,
        input:focus-visible,
        summary:focus-visible,
        a:focus-visible {
            outline: 2px solid #8FB0D6 !important;
            outline-offset: 2px !important;
            box-shadow: none !important;
        }
        .cc-eyebrow {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #9AA8BE;
            margin: 0 0 0.25rem 0;
        }
        .cc-title {
            font-size: clamp(1.65rem, 2.4vw, 2.15rem);
            font-weight: 700;
            letter-spacing: -0.025em;
            line-height: 1.12;
            color: #ECEFF4;
            margin: 0 0 0.3rem 0;
        }
        .cc-subtitle {
            font-size: 0.95rem;
            line-height: 1.45;
            color: #A8B2C3;
            margin: 0;
        }
        .cc-rule {
            border: 0;
            border-top: 1px solid #2D3443;
            margin: 0.85rem 0 1.25rem 0;
        }
        .cc-section-label {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #9AA8BE;
            margin: 0 0 0.55rem 0;
        }
        .cc-divider-label {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            color: #8E99AD;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin: 0.65rem 0 0.35rem 0;
        }
        .cc-divider-label::before,
        .cc-divider-label::after {
            content: "";
            flex: 1;
            height: 1px;
            background: #2D3443;
        }
        .cc-specimen-card {
            background: #1F242E;
            border: 1px solid #323A4A;
            border-radius: 8px;
            padding: 0.8rem;
            margin-top: 0.65rem;
        }
        .cc-specimen-frame {
            background: #0D0F14;
            border: 1px solid #3B4457;
            border-radius: 6px;
            aspect-ratio: 1 / 1;
            width: 100%;
            max-width: 212px;
            margin: 0 auto;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 12px;
            box-sizing: border-box;
        }
        .cc-specimen-frame img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            image-rendering: pixelated;
            display: block;
        }
        .cc-specimen-empty {
            background: #12151C;
            border: 1px solid #323A4A;
            border-radius: 7px;
            width: 100%;
            height: 176px;
            margin: 0.75rem 0 0 0;
            padding: 0.9rem;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            gap: 0.45rem;
        }
        .cc-specimen-empty-inner {
            border: 1px dashed #434E63;
            border-radius: 5px;
            width: 100%;
            height: 100%;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 1rem;
            box-sizing: border-box;
            gap: 0.35rem;
        }
        .cc-specimen-empty-tag {
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #8FB0D6;
        }
        .cc-specimen-empty-copy {
            font-size: 0.84rem;
            line-height: 1.4;
            color: #CFD6E3;
            max-width: 18ch;
        }
        .cc-specimen-meta {
            margin-top: 0.75rem;
            padding-top: 0.65rem;
            border-top: 1px solid #2E3645;
            display: flex;
            flex-direction: column;
            gap: 0.28rem;
        }
        .cc-meta-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.75rem;
            font-size: 0.82rem;
            line-height: 1.35;
            flex-wrap: wrap;
        }
        .cc-meta-key {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #9AA8BE;
        }
        .cc-meta-val {
            color: #ECEFF4;
            font-weight: 500;
            font-variant-numeric: tabular-nums;
            overflow-wrap: anywhere;
            text-align: right;
        }
        .cc-result-card {
            background: #1F242E;
            border: 1px solid #353F52;
            border-left: 4px solid #5E85B0;
            border-radius: 8px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }
        .cc-result-top {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.75rem;
            flex-wrap: wrap;
            margin-bottom: 0.45rem;
        }
        .cc-result-model {
            font-size: 0.78rem;
            color: #A8B2C3;
            font-weight: 500;
        }
        .cc-result-main {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .cc-predicted-class {
            font-size: clamp(1.85rem, 3.1vw, 2.45rem);
            font-weight: 700;
            letter-spacing: -0.025em;
            line-height: 1.08;
            color: #ECEFF4;
            margin: 0;
            overflow-wrap: anywhere;
        }
        .cc-score-block {
            display: flex;
            flex-direction: column;
            align-items: flex-end;
            gap: 0.1rem;
        }
        .cc-score-value {
            font-size: clamp(1.45rem, 2.4vw, 1.95rem);
            font-weight: 600;
            line-height: 1.1;
            color: #90B8E0;
            font-variant-numeric: tabular-nums;
        }
        .cc-score-label {
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #9AA8BE;
        }
        .cc-truth-row {
            margin-top: 0.85rem;
            padding-top: 0.7rem;
            border-top: 1px solid #2E3645;
            display: flex;
            align-items: center;
            gap: 0.6rem;
            flex-wrap: wrap;
            font-size: 0.88rem;
            color: #E2E7F0;
        }
        .cc-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.2rem 0.58rem;
            border-radius: 999px;
            line-height: 1.25;
        }
        .cc-badge-match {
            background: #1D3129;
            color: #8FC9AD;
            border: 1px solid #3A6352;
        }
        .cc-badge-mismatch {
            background: #352222;
            color: #DFA099;
            border: 1px solid #704341;
        }
        .cc-badge-neutral {
            background: #262D3B;
            color: #B8C3D4;
            border: 1px solid #404B61;
        }
        .cc-chart-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin: 0.25rem 0 0.2rem 0;
        }
        .cc-chart-title {
            font-size: 0.88rem;
            font-weight: 600;
            color: #ECEFF4;
            margin: 0;
        }
        .cc-chart-sub {
            font-size: 0.75rem;
            color: #A8B2C3;
            margin: 0;
        }
        .cc-note {
            font-size: 0.8rem;
            line-height: 1.48;
            color: #A8B2C3;
            background: #1F242E;
            border: 1px solid #323A4A;
            border-radius: 7px;
            padding: 0.65rem 0.85rem;
            margin-top: 0.35rem;
        }
        .cc-empty-card {
            background: #1F242E;
            border: 1px solid #323A4A;
            border-radius: 8px;
            padding: 1.4rem 1.45rem;
            margin-bottom: 0.85rem;
        }
        .cc-empty-heading {
            font-size: 1.25rem;
            font-weight: 650;
            letter-spacing: -0.015em;
            color: #ECEFF4;
            margin: 0.15rem 0 0.5rem 0;
        }
        .cc-empty-body {
            font-size: 0.92rem;
            line-height: 1.55;
            color: #BBC4D4;
            margin: 0 0 1rem 0;
        }
        .cc-class-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
            margin-top: 0.45rem;
        }
        .cc-class-pill {
            font-size: 0.78rem;
            font-weight: 500;
            color: #DCE3EE;
            background: #262D3B;
            border: 1px solid #3C4659;
            border-radius: 5px;
            padding: 0.24rem 0.55rem;
            line-height: 1.3;
        }
        .cc-step-card {
            background: #1F242E;
            border: 1px solid #323A4A;
            border-radius: 7px;
            padding: 0.65rem;
            height: 100%;
            box-sizing: border-box;
        }
        .cc-step-frame {
            background: #0D0F14;
            border: 1px solid #3B4457;
            border-radius: 5px;
            aspect-ratio: 1 / 1;
            width: 100%;
            max-width: 200px;
            margin: 0 auto 0.55rem auto;
            padding: 8px;
            box-sizing: border-box;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .cc-step-frame img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            display: block;
        }
        .cc-step-frame.pixelated img {
            image-rendering: pixelated;
        }
        .cc-step-title {
            font-size: 0.8rem;
            font-weight: 600;
            color: #ECEFF4;
            margin: 0 0 0.15rem 0;
        }
        .cc-step-desc {
            font-size: 0.75rem;
            line-height: 1.35;
            color: #A8B2C3;
            margin: 0;
        }
        .cc-kv-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }
        .cc-kv-item {
            background: #252B37;
            border: 1px solid #394356;
            border-radius: 6px;
            padding: 0.6rem 0.75rem;
        }
        .cc-kv-label {
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #9AA8BE;
            margin-bottom: 0.2rem;
        }
        .cc-kv-value {
            font-size: 0.88rem;
            font-weight: 600;
            color: #ECEFF4;
            font-variant-numeric: tabular-nums;
            overflow-wrap: anywhere;
        }
        .cc-kv-mono {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.8rem;
            font-weight: 500;
        }
        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] {
                padding-top: 0.85rem;
                padding-left: 0.95rem;
                padding-right: 0.95rem;
            }
            .cc-specimen-empty {
                height: auto;
                min-height: 112px;
                padding: 0.65rem;
            }
            .cc-specimen-frame {
                max-width: 224px;
            }
            .cc-result-card {
                padding: 1rem;
            }
            .cc-score-block {
                align-items: flex-start;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def registry_ready() -> bool:
    if not ALL_MODELS_REGISTRY.is_file():
        return False
    try:
        paths = resolve_registry(ALL_MODELS_REGISTRY)
        return bool(paths) and all(path.is_file() for path in paths.values())
    except (OSError, ValueError, TypeError):
        return False


@st.cache_resource(show_spinner=False)
def candidates(registry: str):
    resolved = resolve_registry(registry)
    return demo_candidates(resolved), resolved


@st.cache_resource(show_spinner=False)
def model_for(meta_path: str):
    return load_checkpoint(meta_path)


@st.cache_resource(show_spinner=False)
def test_images():
    return load_split("test")


def _pick_random_test_image() -> None:
    """Select a new Fashion-MNIST test index different from the current one."""
    rng = np.random.default_rng()
    previous = st.session_state.get("test_index")
    new_index = int(rng.integers(10000))
    if previous is not None and new_index == previous:
        new_index = (new_index + 1) % 10000
    st.session_state["test_index"] = new_index
    st.session_state["active_source"] = "test"
    st.session_state["upload_error"] = None


def _activate_stored_upload() -> None:
    """Switch active view back to the currently attached uploaded photo."""
    if st.session_state.get("upload_bytes") is not None:
        st.session_state["active_source"] = "upload"


def _on_invert_change() -> None:
    """Keep uploaded photo active when adjusting inversion settings."""
    if st.session_state.get("upload_bytes") is not None:
        st.session_state["active_source"] = "upload"


def _sync_upload_state(uploaded_file) -> None:
    """Synchronize uploaded file widget state while preserving selection across model switches."""
    if uploaded_file is not None:
        token = (uploaded_file.name, uploaded_file.size, getattr(uploaded_file, "file_id", None))
        if token != st.session_state.get("upload_token"):
            st.session_state["upload_token"] = token
            st.session_state["upload_name"] = uploaded_file.name
            st.session_state["upload_bytes"] = uploaded_file.getvalue()
            st.session_state["active_source"] = "upload"
            st.session_state["upload_error"] = None
    else:
        # User cleared the file uploader.
        if st.session_state.get("upload_token") is not None:
            st.session_state["upload_token"] = None
            st.session_state["upload_name"] = None
            st.session_state["upload_bytes"] = None
            st.session_state["upload_error"] = None
            if st.session_state.get("active_source") == "upload":
                st.session_state["active_source"] = None


def _render_specimen_panel(image28, *, source_label: str, inverted: bool, input_shape_text: str) -> None:
    """Render the dark square garment plate and structured metadata."""
    data_uri = encode_png_data_uri(image28, pixel_size=280)
    prepared_note = "28 × 28 grayscale · inverted" if inverted else "28 × 28 grayscale"
    safe_source = html.escape(source_label)
    safe_shape = html.escape(input_shape_text)
    st.markdown(
        f"""
        <div class="cc-specimen-card">
            <div class="cc-specimen-frame">
                <img src="{data_uri}" alt="Prepared 28 by 28 grayscale garment image" />
            </div>
            <div class="cc-specimen-meta">
                <div class="cc-meta-row">
                    <span class="cc-meta-key">Prepared image</span>
                    <span class="cc-meta-val">{prepared_note}</span>
                </div>
                <div class="cc-meta-row">
                    <span class="cc-meta-key">Model input shape</span>
                    <span class="cc-meta-val">{safe_shape}</span>
                </div>
                <div class="cc-meta-row">
                    <span class="cc-meta-key">Source</span>
                    <span class="cc-meta-val">{safe_source}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_empty_specimen() -> None:
    """Render a quiet dark square placeholder frame before an image is loaded."""
    st.markdown(
        """
        <div class="cc-specimen-empty" aria-label="Empty garment preview frame">
            <div class="cc-specimen-empty-inner">
                <div class="cc-specimen-empty-tag">Prepared image · 28 × 28</div>
                <div class="cc-specimen-empty-copy">Load a Fashion-MNIST sample or upload a clothing photo</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_prediction_panel(ranked, truth, display_name: str) -> None:
    """Render the prominent prediction card, 10-class bar chart, and calibration note."""
    top_class, top_score = ranked[0]
    safe_class = html.escape(top_class)
    safe_model = html.escape(display_name)
    score_pct = f"{top_score * 100:.1f}%"

    if truth is not None:
        true_name = CLASS_NAMES[truth]
        is_match = true_name == top_class
        badge_cls = "cc-badge-match" if is_match else "cc-badge-mismatch"
        badge_text = "Match" if is_match else "Mismatch"
        truth_html = (
            f'<span class="cc-badge {badge_cls}">{badge_text}</span>'
            f'<span>True label: <strong>{html.escape(true_name)}</strong></span>'
        )
    else:
        truth_html = (
            '<span class="cc-badge cc-badge-neutral">Uploaded photo</span>'
            '<span>Ground-truth label is not available for custom uploads.</span>'
        )

    st.markdown(
        f"""
        <section class="cc-result-card" aria-label="Classification prediction">
            <div class="cc-result-top">
                <span class="cc-section-label" style="margin:0;">Predicted category</span>
                <span class="cc-result-model">{safe_model}</span>
            </div>
            <div class="cc-result-main">
                <div class="cc-predicted-class" role="heading" aria-level="2">{safe_class}</div>
                <div class="cc-score-block">
                    <span class="cc-score-value">{score_pct}</span>
                    <span class="cc-score-label">Softmax score</span>
                </div>
            </div>
            <div class="cc-truth-row">{truth_html}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="cc-chart-header">
            <p class="cc-chart-title">Softmax scores</p>
            <p class="cc-chart-sub">All 10 categories, sorted descending</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.altair_chart(build_scores_chart(ranked), width="stretch", theme=None)

    st.markdown(
        """
        <div class="cc-note">
            Softmax scores are uncalibrated outputs rather than guaranteed probabilities.
            Real-world photos differ from centered 28 × 28 grayscale Fashion-MNIST product
            images, so predictions on custom uploads can be less reliable.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_empty_prediction_panel(upload_error: str | None) -> None:
    """Render an intentional empty state (or recovery guidance after an unreadable upload)."""
    pills_html = "".join(
        f'<span class="cc-class-pill">{html.escape(name)}</span>' for name in CLASS_NAMES
    )
    if upload_error:
        st.markdown(
            """
            <section class="cc-empty-card" aria-label="Upload recovery">
                <p class="cc-eyebrow">Input required</p>
                <h2 class="cc-empty-heading">Upload could not be read</h2>
                <p class="cc-empty-body">
                    The selected file could not be decoded as a valid image. Choose another
                    PNG, JPG, JFIF, WEBP, or BMP photo on the left, or load a Fashion-MNIST
                    test garment below.
                </p>
            </section>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Load a Fashion-MNIST test image",
            key="empty_error_sample_btn",
            on_click=_pick_random_test_image,
            width="stretch",
        )
        return

    st.markdown(
        f"""
        <section class="cc-empty-card" aria-label="Ready to classify">
            <p class="cc-eyebrow">Ready to classify</p>
            <h2 class="cc-empty-heading">Inspect a garment prediction</h2>
            <p class="cc-empty-body">
                Load a random sample from the 10,000-image Fashion-MNIST test set to see the
                28 × 28 grayscale input, predicted class, ground-truth match, and all ten
                softmax scores—or upload your own clothing photo on the left.
            </p>
            <p class="cc-section-label" style="margin-bottom:0.2rem;">10 Clothing categories</p>
            <div class="cc-class-pills">{pills_html}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.button(
        "Load a sample test image",
        key="empty_state_sample_btn",
        on_click=_pick_random_test_image,
        width="stretch",
    )


def _render_preprocessing_expander(steps, image28, inverted: bool, meta: dict) -> None:
    """Render the expandable preprocessing details section."""
    model_key = meta["model"]
    input_shape = tuple(meta.get("input_shape", SHAPES.get(model_key, (28, 28, 1))))
    shape_text = format_shape(input_shape)
    prep_note = MODEL_PREPROCESSING_NOTES.get(
        model_key,
        f"Prepared 28 × 28 image is formatted to {shape_text} for {model_key}.",
    )

    with st.expander("Preprocessing details", expanded=False):
        st.markdown(
            f"""
            <div class="cc-kv-grid">
                <div class="cc-kv-item">
                    <div class="cc-kv-label">Prepared image</div>
                    <div class="cc-kv-value">28 × 28 grayscale (uint8)</div>
                </div>
                <div class="cc-kv-item">
                    <div class="cc-kv-label">Selected model input shape</div>
                    <div class="cc-kv-value">{html.escape(shape_text)}</div>
                </div>
            </div>
            <p class="cc-subtitle" style="margin-bottom:0.85rem;">
                {html.escape(prep_note)}
            </p>
            """,
            unsafe_allow_html=True,
        )

        if steps is not None:
            c1, c2, c3 = st.columns(3, gap="medium")
            step_specs = [
                (
                    c1,
                    "1. Grayscale",
                    "Converted to 1-channel grayscale and bounded to 512 px max side.",
                    encode_png_data_uri(steps["grayscale"]),
                    False,
                ),
                (
                    c2,
                    "2. Cleaned",
                    "Inverted and background level subtracted to black."
                    if inverted
                    else "Background level subtracted to black without inversion.",
                    encode_png_data_uri(steps["cleaned"]),
                    False,
                ),
                (
                    c3,
                    "3. Prepared image (28 × 28)",
                    "Cropped to garment, square-padded, and resized to 28 × 28.",
                    encode_png_data_uri(steps["model_input"], pixel_size=224),
                    True,
                ),
            ]
            for col, title, desc, uri, pixelated in step_specs:
                frame_cls = "cc-step-frame pixelated" if pixelated else "cc-step-frame"
                with col:
                    st.markdown(
                        f"""
                        <div class="cc-step-card">
                            <div class="{frame_cls}">
                                <img src="{uri}" alt="{html.escape(title)}" />
                            </div>
                            <p class="cc-step-title">{html.escape(title)}</p>
                            <p class="cc-step-desc">{html.escape(desc)}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        elif image28 is not None:
            uri = encode_png_data_uri(image28, pixel_size=224)
            col_img, col_txt = st.columns([1, 2.5], gap="medium")
            with col_img:
                st.markdown(
                    f"""
                    <div class="cc-step-card">
                        <div class="cc-step-frame pixelated">
                            <img src="{uri}" alt="Prepared Fashion-MNIST image" />
                        </div>
                        <p class="cc-step-title">Prepared image (28 × 28)</p>
                        <p class="cc-step-desc">Official Fashion-MNIST test sample.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_txt:
                st.markdown(
                    f"""
                    <p class="cc-empty-body" style="margin-top:0.25rem;">
                        Fashion-MNIST test images are already centered 28 × 28 grayscale garments
                        on a black background, so upload cropping and background inversion are skipped.
                        Before inference, <code>preprocess_images(image, "{html.escape(model_key)}")</code>
                        transforms the 28 × 28 prepared image into the model's exact
                        <strong>{html.escape(shape_text)}</strong> input tensor.
                    </p>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.caption(
                "Load a Fashion-MNIST test image or upload a photo to inspect the prepared "
                "28 × 28 input and intermediate upload preprocessing stages."
            )


def _render_model_details_expander(experiment: str, meta: dict) -> None:
    """Render the expandable model details section containing run ID and validation macro-F1."""
    input_shape = format_shape(meta.get("input_shape", SHAPES.get(meta["model"], (28, 28, 1))))
    val_f1 = f"{meta['best_val_macro_f1']:.4f}"
    run_id = str(meta["run_id"])
    total_params = meta.get("total_params")
    params_text = f"{int(total_params):,}" if total_params is not None else "—"

    with st.expander("Model details", expanded=False):
        st.markdown(
            f"""
            <div class="cc-kv-grid">
                <div class="cc-kv-item">
                    <div class="cc-kv-label">Experiment</div>
                    <div class="cc-kv-value">{html.escape(model_display_name(experiment, meta))}</div>
                </div>
                <div class="cc-kv-item">
                    <div class="cc-kv-label">Validation macro-F1</div>
                    <div class="cc-kv-value">{html.escape(val_f1)}</div>
                </div>
                <div class="cc-kv-item">
                    <div class="cc-kv-label">Model input shape</div>
                    <div class="cc-kv-value">{html.escape(input_shape)}</div>
                </div>
                <div class="cc-kv-item">
                    <div class="cc-kv-label">Architecture key</div>
                    <div class="cc-kv-value cc-kv-mono">{html.escape(str(meta['model']))}</div>
                </div>
                <div class="cc-kv-item">
                    <div class="cc-kv-label">Parameters</div>
                    <div class="cc-kv-value">{html.escape(params_text)}</div>
                </div>
                <div class="cc-kv-item">
                    <div class="cc-kv-label">Run ID</div>
                    <div class="cc-kv-value cc-kv-mono">{html.escape(run_id)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Default model is the main experiment (E01–E08) with the highest validation "
            "macro-F1. Held-out test metrics are never used for model selection, and every "
            "checkpoint is verified against its recorded SHA-256 checksum on load."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--registry",
        default=os.environ.get("CLOTHING_REGISTRY", str(ALL_MODELS_REGISTRY)),
    )
    args, _ = parser.parse_known_args()

    inject_styles()

    # Ensure model registry is prepared before rendering controls.
    if Path(args.registry) == ALL_MODELS_REGISTRY and not registry_ready():
        if not (MODELS_DIR / "model_repository").is_dir() and not any(MODELS_DIR.glob("*.zip")):
            st.markdown(
                """
                <p class="cc-eyebrow">Fashion-MNIST · Deep Learning Demo</p>
                <h1 class="cc-title">Clothing Classifier</h1>
                <p class="cc-subtitle">Fashion-MNIST classification across 10 clothing categories.</p>
                <hr class="cc-rule" />
                """,
                unsafe_allow_html=True,
            )
            st.error(
                'Model files are missing. Place `model_repository.zip` (or the extracted '
                '`model_repository/` folder) inside the repository folder `all models/`, '
                "then reload this page."
            )
            st.stop()
        try:
            with st.spinner("Preparing and verifying model checkpoints (first start only)..."):
                prepare_models()
        except Exception as exc:  # noqa: BLE001 - actionable message for the user
            st.error(
                f"Could not prepare the model files: {exc}. Verify that `all models/` "
                "contains a valid model archive and reload this page."
            )
            st.stop()

    try:
        metas, paths = candidates(args.registry)
    except Exception as exc:  # noqa: BLE001 - shown to the user
        st.error(
            f"Could not read the model registry `{args.registry}`: {exc}. "
            "Check the `--registry` path or regenerate `all models/registry.json` with "
            "`python -m scripts.prepare_models`."
        )
        st.stop()

    if not metas:
        st.error(
            f"The registry `{args.registry}` lists no main experiments (E01–E08). "
            "Place the model archive in `all models/`, delete `all models/registry.json`, "
            "and reload this page."
        )
        st.stop()

    # Compact top header with model selector immediately visible.
    hdr_left, hdr_right = st.columns([1.45, 1.0], gap="large", vertical_alignment="bottom")
    with hdr_left:
        st.markdown(
            """
            <header>
                <p class="cc-eyebrow">Fashion-MNIST · Deep Learning Demo</p>
                <h1 class="cc-title">Clothing Classifier</h1>
                <p class="cc-subtitle">Fashion-MNIST classification across 10 clothing categories.</p>
            </header>
            """,
            unsafe_allow_html=True,
        )
    with hdr_right:
        comparison_mode = st.session_state.get("comparison_mode", False)
        default_experiment = next(iter(metas))  # Highest validation macro-F1 (E04)
        ordered_experiments = sorted(metas)     # Display in E01, E02, ..., E08 order
        experiment = st.selectbox(
            "Model",
            options=ordered_experiments,
            index=ordered_experiments.index(default_experiment),
            format_func=lambda exp: model_display_name(exp, metas[exp]),
            key="selected_experiment",
            disabled=comparison_mode,
            help=(
                f"Ordered by experiment ID (E01–E08). Default is {default_experiment} "
                "(highest validation macro-F1). Switch models to compare predictions on the same image."
            ),
        )
        if comparison_mode:
            if st.button("Select single mode", key="single_mode"):
                st.session_state["comparison_mode"] = False
                st.rerun()
        else:
            comparison_button = st.empty()

    startup_status.empty()
    st.session_state["startup_complete"] = True
    st.markdown('<hr class="cc-rule" />', unsafe_allow_html=True)

    workspace_loader = st.empty()
    workspace_visibility = st.empty()
    if not st.session_state.get("workspace_ready", False):
        workspace_visibility.markdown(
            '<style>.st-key-workspace_area { display: none; }</style>',
            unsafe_allow_html=True,
        )
        workspace_loader.markdown(
            '<div class="workspace-loading" role="status" aria-live="polite">'
            '<span class="workspace-loading-ring" aria-hidden="true"></span>'
            '<span>Preparing the image and prediction workspace...</span></div>',
            unsafe_allow_html=True,
        )

    with st.container(key="workspace_area"):
        left_col, right_col = st.columns([1.0, 1.32], gap="large")

        display_name = model_display_name(experiment, metas[experiment])
        meta = metas[experiment]
        model = None
        if not comparison_mode:
            try:
                with st.spinner(f"Loading {display_name}..."):
                    model, meta = model_for(str(paths[experiment]))
            except Exception as exc:  # noqa: BLE001 - shown to the user
                workspace_visibility.empty()
                workspace_loader.empty()
                st.error(f"Could not load {display_name}: {exc}.")
                st.stop()

        input_shape_text = format_shape(
            meta.get("input_shape", SHAPES.get(meta["model"], (28, 28, 1)))
        )

        image28 = None
        truth = None
        inverted = False
        steps = None
        source_label = ""
        upload_error = None

        with left_col:
            st.markdown('<p class="cc-section-label">Garment input</p>', unsafe_allow_html=True)

            active_source = st.session_state.get("active_source")
            primary_label = "Pick another image" if active_source == "test" else "Try a test image"
            st.button(
                primary_label,
                key="test_image_btn",
                type="primary",
                on_click=_pick_random_test_image,
                width="stretch",
            )

            # Placeholder keeps the dark square garment plate directly beneath the primary action
            # while the uploader and settings widgets remain in a stable tree position below.
            specimen_slot = st.empty()

            st.markdown('<div class="cc-divider-label">or</div>', unsafe_allow_html=True)

            uploaded_file = st.file_uploader(
                "Upload a photo",
                type=SUPPORTED_UPLOAD_TYPES,
                key="photo_uploader",
                help="PNG, JPG, JFIF, WEBP, or BMP. Converted to a centered 28 × 28 grayscale image.",
            )
            _sync_upload_state(uploaded_file)

            if (
                st.session_state.get("active_source") == "test"
                and st.session_state.get("upload_bytes") is not None
            ):
                upload_name = st.session_state.get("upload_name") or "uploaded photo"
                st.button(
                    f"Use uploaded photo ({upload_name})",
                    key="resume_upload_btn",
                    on_click=_activate_stored_upload,
                    width="stretch",
                )

            with st.expander("Image settings", expanded=False):
                invert_choice = st.radio(
                    "Invert colours",
                    options=INVERT_OPTIONS,
                    index=0,
                    format_func=INVERT_LABELS.get,
                    key="invert_mode",
                    on_change=_on_invert_change,
                    help="Fashion-MNIST shows light garments on a black background.",
                )
                if st.session_state.get("upload_bytes") is None:
                    st.caption("Applies to uploaded photos. Fashion-MNIST test images are not inverted.")

            # Resolve active input image after widget sync.
            active_source = st.session_state.get("active_source")
            if active_source == "upload" and st.session_state.get("upload_bytes") is not None:
                raw_bytes = st.session_state["upload_bytes"]
                upload_name = st.session_state.get("upload_name") or "uploaded photo"
                try:
                    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                        steps = prepare_upload(pil_img, INVERT_VALUES[invert_choice])
                    image28 = steps["model_input"]
                    inverted = steps["inverted"]
                    source_label = upload_name
                    st.session_state["upload_error"] = None
                except UnidentifiedImageError:
                    upload_error = "Unsupported or corrupted image file."
                    st.session_state["upload_error"] = upload_error
                    st.error(
                        f"Could not read `{upload_name}` as an image. The file appears "
                        "corrupted or is not a valid PNG, JPG, JFIF, WEBP, or BMP photo. "
                        "Upload another image or click **Try a test image** above."
                    )
                except (OSError, ValueError) as exc:
                    upload_error = str(exc)
                    st.session_state["upload_error"] = upload_error
                    st.error(
                        f"Could not read `{upload_name}` as an image ({exc}). "
                        "Upload a valid PNG, JPG, JFIF, WEBP, or BMP photo, or click "
                        "**Try a test image** above."
                    )
            elif active_source == "test" and st.session_state.get("test_index") is not None:
                with st.spinner("Loading Fashion-MNIST test images..."):
                    images, ys = test_images()
                idx = int(st.session_state["test_index"])
                image28 = images[idx]
                truth = int(ys[idx])
                source_label = f"Fashion-MNIST test #{idx}"

            with specimen_slot.container():
                if image28 is not None:
                    _render_specimen_panel(
                        image28,
                        source_label=source_label,
                        inverted=inverted,
                        input_shape_text=input_shape_text,
                    )
                else:
                    _render_empty_specimen()

        if not comparison_mode:
            if comparison_button.button("Apply all models", disabled=image28 is None, key="all_models"):
                st.session_state["comparison_mode"] = True
                st.rerun()

        with right_col:
            if comparison_mode and image28 is not None:
                st.subheader("All model predictions")
                if truth is None:
                    st.caption("Correctness is unavailable for uploaded images without a true label.")
                image_key = hashlib.sha256(np.asarray(image28, dtype=np.uint8).tobytes()).hexdigest()
                results = st.session_state.get("comparison_results", {})
                if st.session_state.get("comparison_image") != image_key:
                    results = {}
                    st.session_state["comparison_image"] = image_key
                for model_id in sorted(MODEL_LABELS):
                    if model_id not in metas:
                        st.warning(f"{model_display_name(model_id)} is unavailable in the registry.")
                        continue
                    try:
                        if model_id not in results:
                            with st.spinner(f"Loading and running {model_display_name(model_id)}..."):
                                current_model, current_meta = model_for(str(paths[model_id]))
                                batch = preprocess_images(image28[np.newaxis], current_meta["model"])
                                results[model_id] = ranked_scores(current_model(batch, training=False).numpy()[0])
                        ranked = results[model_id]
                        predicted, score = ranked[0]
                        mark = "" if truth is None else (" ✅" if predicted == CLASS_NAMES[truth] else " ❌")
                        with st.expander(f"{model_display_name(model_id)} · {predicted} · {score:.1%}{mark}"):
                            if truth is not None:
                                st.write(f"True label: {CLASS_NAMES[truth]}")
                            st.altair_chart(build_scores_chart(ranked), width="stretch")
                            st.caption(f"Validation macro-F1: {metas[model_id]['best_val_macro_f1']:.4f} · Run: {metas[model_id]['run_id']}")
                    except Exception as exc:  # noqa: BLE001 - allow remaining models to run
                        st.error(f"{model_display_name(model_id)}: {exc}")
                st.session_state["comparison_results"] = results
                st.caption("Percentages are softmax scores and are not calibrated probabilities.")
            elif comparison_mode:
                _render_empty_prediction_panel(upload_error)
            elif image28 is not None:
                with st.spinner(f"Running inference with {display_name}..."):
                    batch = preprocess_images(image28[np.newaxis], meta["model"])
                    scores = model(batch, training=False).numpy()[0]
                ranked = ranked_scores(scores)
                _render_prediction_panel(ranked, truth, display_name)
            else:
                _render_empty_prediction_panel(upload_error)

        st.markdown('<hr class="cc-rule" />', unsafe_allow_html=True)
        if not comparison_mode:
            _render_preprocessing_expander(steps, image28, inverted, meta)
            _render_model_details_expander(experiment, meta)

    workspace_visibility.empty()
    workspace_loader.empty()
    st.session_state["workspace_ready"] = True


if __name__ == "__main__":
    main()
