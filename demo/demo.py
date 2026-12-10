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
import logging
import os
import sys
from pathlib import Path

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
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from scripts.prepare_models import MODELS_DIR, prepare as prepare_models
from src.demo_input import demo_candidates, ranked_scores, prepare_upload
from src.evaluate import load_checkpoint, load_split, resolve_registry
from src.member2_data import CLASS_NAMES
from src.preprocessing import preprocess_images

parser = argparse.ArgumentParser()
ALL_MODELS_REGISTRY = MODELS_DIR / "registry.json"  # written by scripts.prepare_models
parser.add_argument("--registry", default=os.environ.get("CLOTHING_REGISTRY", str(ALL_MODELS_REGISTRY)))
args, _ = parser.parse_known_args()

st.set_page_config(page_title="Clothing CNN demo", page_icon="👕", layout="centered")
st.title("Fashion-MNIST clothing classifier")

def registry_ready():
    if not ALL_MODELS_REGISTRY.is_file():
        return False
    try:
        paths = resolve_registry(ALL_MODELS_REGISTRY)
        return bool(paths) and all(path.is_file() for path in paths.values())
    except (OSError, ValueError, TypeError):
        return False


if Path(args.registry) == ALL_MODELS_REGISTRY and not registry_ready():
    if not (MODELS_DIR / "model_repository").is_dir() and not any(MODELS_DIR.glob("*.zip")):
        st.error('No models yet. Put the model ZIP file into the repository folder "all models" '
                 "and reload this page.")
        st.stop()
    try:
        with st.spinner('Preparing model registry (first start only) ...'):
            prepare_models()
    except Exception as exc:  # noqa: BLE001 - shown to the user
        st.error(f'Could not prepare model files: {exc}')
        st.stop()


@st.cache_resource
def candidates(registry):
    return demo_candidates(resolve_registry(registry)), resolve_registry(registry)


@st.cache_resource
def model_for(meta_path):
    return load_checkpoint(meta_path)


@st.cache_resource
def test_images():
    return load_split("test")


try:
    metas, paths = candidates(args.registry)
except Exception as exc:  # noqa: BLE001 - shown to the user
    st.error(f"Could not read the model registry `{args.registry}`: {exc}")
    st.stop()
if not metas:
    st.error(f"The registry `{args.registry}` lists no main experiment (E01-E08). "
             "Put the model ZIP file into the folder `all models`, delete "
             "`all models/registry.json` and reload the page.")
    st.stop()

labels = {e: f"{e} - {m['model']} (val Macro-F1 {m['best_val_macro_f1']:.4f})" for e, m in metas.items()}
experiment = st.sidebar.selectbox("Model", list(metas), format_func=labels.get, index=0)
st.sidebar.caption("The default is the main experiment with the highest validation Macro-F1.")
try:
    model, meta = model_for(str(paths[experiment]))
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load {experiment}: {exc}. Expected the checkpoint next to its metadata "
             f"at `{paths[experiment].parents[3] / metas[experiment]['checkpoint']}`.")
    st.stop()

source = st.radio("Input", ("Upload an image", "Random Fashion-MNIST test image"), horizontal=True)
invert = st.sidebar.selectbox("Invert colours", ("auto", "yes", "no"), index=0,
                              help="Fashion-MNIST shows light garments on a black background.")
image28, truth, inverted, steps = None, None, False, None
if source == "Upload an image":
    upload = st.file_uploader("Clothing photo (PNG, JPG, JFIF, WEBP or BMP)", type=["png", "jpg", "jpeg", "jfif", "jpe", "webp", "bmp"])
    if upload is not None:
        try:
            steps = prepare_upload(Image.open(upload), {"auto": "auto", "yes": True, "no": False}[invert])
            image28, inverted = steps["model_input"], steps["inverted"]
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"This file could not be read as an image: {exc}")
else:
    if st.button("Pick another image") or "test_index" not in st.session_state:
        st.session_state.test_index = int(np.random.default_rng().integers(10000))
    images, ys = test_images()
    image28, truth = images[st.session_state.test_index], int(ys[st.session_state.test_index])

if steps is not None:
    st.markdown("**Preprocessing of the uploaded photo**")
    c1, c2, c3 = st.columns(3)
    c1.image(steps["grayscale"], caption="1. Grayscale", width=168)
    c2.image(steps["cleaned"], caption="2. Inverted, background set to black" if inverted
             else "2. Background set to black", width=168)
    c3.image(Image.fromarray(steps["model_input"]).resize((168, 168), Image.Resampling.NEAREST),
             caption="3. Cropped and resized to 28 x 28", width=168)

if image28 is not None:
    scores = model(preprocess_images(image28[np.newaxis], meta["model"]), training=False).numpy()[0]
    ranked = ranked_scores(scores)
    left, right = st.columns([1, 2])
    with left:
        st.image(Image.fromarray(image28).resize((168, 168), Image.Resampling.NEAREST),
                 caption="Model input (28 x 28)" + (", inverted" if inverted else ""))
    with right:
        st.subheader(f"Prediction: {ranked[0][0]}")
        st.write(f"Score: {ranked[0][1]:.3f}")
        if truth is not None:
            ok = CLASS_NAMES[truth] == ranked[0][0]
            st.write(f"True label: **{CLASS_NAMES[truth]}** {'✅' if ok else '❌'}")
    st.bar_chart(pd.DataFrame({"score": scores}, index=list(CLASS_NAMES)), horizontal=True)
    st.caption(f"{experiment} · run {meta['run_id']} · {meta['model']}")

st.info("Real photos differ from Fashion-MNIST (centred 28 x 28 grayscale product images), so "
        "predictions on them can be wrong. Scores are softmax outputs, not calibrated confidence.")
