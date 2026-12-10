"""Turn an uploaded photo into a Fashion-MNIST-style 28 x 28 input (used by demo/demo.py).

Fashion-MNIST garments are light objects on a pure black background, cropped
so the garment fills the frame. An uploaded photo goes through the same steps:

1. convert to grayscale (one channel, 0-255);
2. invert when the background is brighter than the garment (typical photo);
3. subtract the background level so the background becomes black, and stretch
   the garment to the full 0-255 range;
4. crop to the garment, pad to a square with black and resize to 28 x 28.
"""
import numpy as np
from PIL import Image, ImageOps

from .member2_data import CLASS_NAMES
from .utils import read_json

MAX_SIDE = 512  # large photos are shrunk first; 28 x 28 needs no more detail


def _border(pixels):
    return np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])


def prepare_upload(image, invert="auto", size=28):
    """Return the preprocessing steps of an uploaded PIL image.

    Keys: "grayscale" (uint8 photo), "cleaned" (uint8, inverted, black background),
    "model_input" (uint8 size x size) and "inverted" (bool).
    """
    gray = ImageOps.exif_transpose(image).convert("L")
    if gray.width == 0 or gray.height == 0:
        raise ValueError("Empty image")
    gray.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)

    if invert == "auto":
        h, w = pixels.shape
        centre = pixels[h // 4: max(h // 4 + 1, 3 * h // 4), w // 4: max(w // 4 + 1, 3 * w // 4)]
        invert = bool(_border(pixels).mean() > centre.mean())
    work = 255.0 - pixels if invert else pixels.copy()

    # Background to black: remove the typical border level, then stretch the garment.
    work = np.clip(work - np.median(_border(work)), 0, None)
    top = np.percentile(work, 99.5)
    work = np.clip(work * (255.0 / top), 0, 255) if top > 0 else work
    cleaned = work.astype(np.uint8)

    # Crop to the garment (pixels clearly above the black background).
    rows, cols = np.nonzero(cleaned > 40)
    if rows.size:
        cleaned_crop = cleaned[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1]
    else:
        cleaned_crop = cleaned
    crop = Image.fromarray(cleaned_crop)
    side = max(crop.size)
    square = Image.new("L", (side, side), 0)
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    small = square.resize((size, size), Image.Resampling.LANCZOS)
    return {"grayscale": np.asarray(gray, dtype=np.uint8), "cleaned": cleaned,
            "model_input": np.asarray(small, dtype=np.uint8), "inverted": bool(invert)}


def to_fashion_mnist(image, invert="auto", size=28):
    """Return (uint8 array (size, size), inverted: bool) from a PIL image."""
    steps = prepare_upload(image, invert, size)
    return steps["model_input"], steps["inverted"]


def ranked_scores(scores):
    """[(class name, score)] sorted from most to least likely."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if scores.shape != (len(CLASS_NAMES),):
        raise ValueError("Expected 10 class scores")
    return sorted(zip(CLASS_NAMES, scores.tolist()), key=lambda p: -p[1])


def demo_candidates(registry_entries):
    """{experiment: metadata} for main experiments, best validation Macro-F1 first (selection never uses test)."""
    metas = {e: read_json(p) for e, p in registry_entries.items() if e.startswith("E")}
    return dict(sorted(metas.items(), key=lambda kv: -kv[1]["best_val_macro_f1"]))
