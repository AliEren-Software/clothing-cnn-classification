"""Turn an uploaded photo into a Fashion-MNIST-style 28 x 28 input (used by demo/demo.py).

Fashion-MNIST garments are light objects centred on a black background. A
typical photo is a dark garment on a light background, so the image is
inverted when its border is brighter than its centre (or when asked).
The object is then padded to a square and resized to 28 x 28.
"""
import numpy as np
from PIL import Image, ImageOps

from .member2_data import CLASS_NAMES
from .utils import read_json


def to_fashion_mnist(image, invert="auto", size=28):
    """Return (uint8 array (28, 28), inverted: bool) from a PIL image."""
    gray = ImageOps.exif_transpose(image).convert("L")
    pixels = np.asarray(gray, dtype=np.float32)
    if pixels.size == 0:
        raise ValueError("Empty image")
    if invert == "auto":
        border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        h, w = pixels.shape
        centre = pixels[h // 4: max(h // 4 + 1, 3 * h // 4), w // 4: max(w // 4 + 1, 3 * w // 4)]
        invert = bool(border.mean() > centre.mean())
    if invert:
        gray = ImageOps.invert(gray)
    side = max(gray.size)
    square = Image.new("L", (side, side), 0)
    square.paste(gray, ((side - gray.width) // 2, (side - gray.height) // 2))
    small = square.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(small, dtype=np.uint8), bool(invert)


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
