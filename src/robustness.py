"""Robustness of approved checkpoints to Gaussian noise and small translations (Eda Özbey).

Corruptions are applied to the raw 28 x 28 Fashion-MNIST images, before each
model's own preprocessing, so every model sees exactly the same corrupted
garment whatever its input scale:

* Gaussian noise: pixels are scaled to [0, 1], N(0, sigma^2) noise is added with
  a fixed seed (identical noise for every model), values are clipped to [0, 1]
  and scaled back to [0, 255].
* Translation: whole-pixel shift right, left, down or up by k pixels; the
  uncovered border is filled with black (0), matching the training
  augmentation's constant zero fill.

Levels come from configs/training.json ("robustness"). The scores are reported
against the clean result of the same model and split; no model is retrained.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf

from .evaluate import (DEFAULT_BATCH, SPLITS, compute_metrics, load_checkpoint, load_split, predict,
                       resolve_registry)
from .shared_data import CLASS_NAMES, DEFAULT_MANIFEST
from .utils import ROOT, environment, read_json, write_json

SEED = 42
DIRECTIONS = {"right": (0, 1), "left": (0, -1), "down": (1, 0), "up": (-1, 0)}


def add_gaussian_noise(images, sigma, seed=SEED):
    """images: (N, 28, 28) in [0, 255]. Returns float32 in [0, 255]."""
    rng = np.random.default_rng(seed)
    x = np.asarray(images, dtype=np.float32) / 255.0
    noisy = np.clip(x + rng.normal(0.0, sigma, size=x.shape).astype(np.float32), 0.0, 1.0)
    return noisy * 255.0


def translate(images, dy, dx):
    """Shift (N, H, W) images by whole pixels with black fill."""
    images = np.asarray(images, dtype=np.float32)
    out = np.zeros_like(images)
    h, w = images.shape[1:]
    src_y = slice(max(0, -dy), h - max(0, dy))
    dst_y = slice(max(0, dy), h - max(0, -dy))
    src_x = slice(max(0, -dx), w - max(0, dx))
    dst_x = slice(max(0, dx), w - max(0, -dx))
    out[:, dst_y, dst_x] = images[:, src_y, src_x]
    return out


def conditions(policy):
    """Ordered list of (name, kind, level, direction, function) corruption conditions."""
    result = [("clean", "clean", 0.0, None, lambda x: np.asarray(x, dtype=np.float32))]
    for sigma in policy["gaussian_noise_std"]:
        result.append((f"noise_{sigma:.2f}", "noise", float(sigma), None,
                       lambda x, s=sigma: add_gaussian_noise(x, s)))
    for k in policy["translation_pixels"]:
        for name, (dy, dx) in DIRECTIONS.items():
            result.append((f"shift_{k}px_{name}", "shift", float(k), name,
                           lambda x, a=dy * k, b=dx * k: translate(x, a, b)))
    return result


def plot_examples(images, labels, conds, path, count=5):
    fig, axes = plt.subplots(count, len(conds), figsize=(1.25 * len(conds), 1.4 * count), squeeze=False)
    corrupted = [fn(images[:count]) for _, _, _, _, fn in conds]
    for row in range(count):
        for col, (name, *_rest) in enumerate(conds):
            ax = axes[row, col]
            ax.imshow(corrupted[col][row], cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
            if row == 0:
                ax.set_title(name.replace("_", "\n", 1), fontsize=6)
        axes[row, 0].text(-3, 14, CLASS_NAMES[labels[row]], fontsize=6, ha="right", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(frame, path):
    """Macro-F1 against severity, one line per model; shifts are averaged over the four directions."""
    clean = frame[frame.kind == "clean"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kind, label in ((axes[0], "noise", "Gaussian noise sigma ([0,1] pixel scale)"),
                            (axes[1], "shift", "Translation (pixels, mean of 4 directions)")):
        part = frame[frame.kind == kind].groupby(["experiment_id", "level"], as_index=False)["macro_f1"].mean()
        part = pd.concat([clean[["experiment_id", "level", "macro_f1"]], part])
        sns.lineplot(data=part, x="level", y="macro_f1", hue="experiment_id", marker="o", ax=ax)
        ax.set(xlabel=label, ylabel="Macro-F1")
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def robustness_registry(registry, output, split="validation", confirm_locked=False,
                        manifest=DEFAULT_MANIFEST, batch_size=DEFAULT_BATCH, limit=None):
    if split == "test" and not confirm_locked:
        raise PermissionError("The official test split is evaluated only after model selection is "
                              "locked. Pass confirm_locked=True (--confirm-locked) to proceed.")
    output = Path(output) / split
    if output.exists():
        raise FileExistsError(f"Select a new robustness output directory: {output}")
    entries = resolve_registry(registry)
    if not entries:
        raise ValueError("Registry has no entries")
    policy = read_json(ROOT / "configs/training.json")["robustness"]
    images, labels = load_split(split, manifest)
    if limit:  # development only: a prefix of the split, recorded in the metadata
        images, labels = images[:limit], labels[:limit]
    conds = conditions(policy)
    corrupted = {name: fn(images) for name, _, _, _, fn in conds}
    output.mkdir(parents=True)
    plot_examples(images, labels, conds, output / "corruption_examples.png")
    rows = []
    for experiment, meta_path in entries.items():
        tf.keras.backend.clear_session()
        model, meta = load_checkpoint(meta_path)
        if meta["experiment_id"] != experiment:
            raise ValueError(f"Registry entry {experiment} points to {meta['experiment_id']}")
        for name, kind, level, direction, _ in conds:
            metrics = compute_metrics(labels, predict(model, corrupted[name], meta["model"], batch_size))
            rows.append({"experiment_id": experiment, "run_id": meta["run_id"], "model": meta["model"],
                         "split": split, "condition": name, "kind": kind, "level": level,
                         "direction": direction, "accuracy": metrics["accuracy"],
                         "macro_f1": metrics["macro_f1"]})
        clean = rows[-len(conds)]
        print(f"{experiment}: clean macro_f1={clean['macro_f1']:.4f}, worst="
              f"{min(r['macro_f1'] for r in rows[-len(conds):]):.4f}")
    frame = pd.DataFrame(rows)
    base = frame[frame.kind == "clean"].set_index("experiment_id")
    frame["delta_accuracy"] = frame.accuracy - frame.experiment_id.map(base.accuracy)
    frame["delta_macro_f1"] = frame.macro_f1 - frame.experiment_id.map(base.macro_f1)
    frame.to_csv(output / "robustness_results.csv", index=False)
    summary = (frame.assign(group=np.where(frame.kind == "shift",
                                           "shift_" + frame.level.astype(int).astype(str) + "px",
                                           frame.condition))
               .groupby(["experiment_id", "group"], sort=False)["macro_f1"].mean().unstack())
    summary.to_csv(output / "robustness_summary_macro_f1.csv")
    plot_curves(frame, output / "robustness_curves.png")
    env = environment()
    env.pop("packages", None)
    write_json(output / "robustness_metadata.json", {
        "split": split, "samples": int(len(labels)), "limit": limit, "policy": policy, "seed": SEED,
        "registry": str(Path(registry).resolve()), "entries": {k: str(v) for k, v in entries.items()},
        "conditions": [c[0] for c in conds], "batch_size": batch_size,
        "noise": "x/255 + N(0, sigma), clipped to [0,1], rescaled to [0,255]; same noise for all models",
        "translation": "whole-pixel shift of the raw 28x28 image, black (0) fill",
        "preprocessing": "corruption on raw 28x28, then preprocess_images(x, model_name), training=False",
        "environment": env,
    })
    return frame, summary
