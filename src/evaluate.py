"""Common evaluation of approved checkpoints (Member 3).

Every model is evaluated with the same rule: raw Fashion-MNIST images in the
approved order are passed batch by batch through `preprocess_images(images,
model_name)` (no augmentation) and the model is called with training=False.
Validation is used while settings are still open. The official test split is
only evaluated with an explicit `confirm_locked=True`, after the team has locked
model selection (gate K3).

The registry has the same format as the benchmark registry: a JSON object that
maps an experiment ID to the absolute or registry-relative path of a completed
official run's metadata.json. The checkpoint is resolved from the metadata as
`<metadata>/../../../<checkpoint>`, exactly as the benchmark does.
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from . import callbacks  # noqa: F401  registers MacroF1 for checkpoints saved with it
from . import data_loader
from .member2_data import CLASS_NAMES, DEFAULT_MANIFEST, MEMBER1_MANIFEST_SHA, read_split, validate_distribution
from .preprocessing import preprocess_images
from .utils import digest, environment, read_json, write_json

MAIN_IDS = tuple(f"E{i:02d}" for i in range(1, 9))
CONTROLLED_IDS = ("A03", "A04")
IDS = MAIN_IDS + CONTROLLED_IDS
SPLITS = ("validation", "test")
DEFAULT_BATCH = 256


# ----------------------------------------------------------------------------- data

def load_split(split, manifest=DEFAULT_MANIFEST):
    """Raw uint8 images (N, 28, 28) and labels of the approved validation or official test split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    _, indices = read_split(manifest)
    (x_train, y_train), (x_test, y_test) = data_loader.load_fashion_mnist()
    validate_distribution(indices, y_train, y_test)
    if split == "validation":
        idx = indices["validation"]
        return x_train[idx], y_train[idx]
    return x_test, y_test


# ----------------------------------------------------------------------------- models

def resolve_registry(registry):
    """Return {experiment_id: metadata_path} for non-null registry entries, in ID order."""
    registry = Path(registry).resolve()
    entries = read_json(registry)
    if not isinstance(entries, dict) or set(entries) - set(IDS):
        raise ValueError(f"Registry keys must be among {IDS}")
    return {e: (registry.parent / entries[e]).resolve() for e in IDS if entries.get(e)}


def load_checkpoint(meta_path, expected_split=MEMBER1_MANIFEST_SHA):
    """Validate a completed official run and load its checkpoint without compiling."""
    meta_path = Path(meta_path)
    meta = read_json(meta_path)
    if meta["status"] != "completed" or meta["mode"] != "official":
        raise ValueError(f"{meta_path}: run is not a completed official run")
    if expected_split and meta["split"]["sha256"] != expected_split:
        raise ValueError(f"{meta_path}: run used a different split manifest")
    if tuple(meta["class_names"]) != CLASS_NAMES:
        raise ValueError(f"{meta_path}: unexpected class order")
    checkpoint = meta_path.parents[3] / meta["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    if digest(checkpoint) != meta["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {checkpoint}")
    model = tf.keras.models.load_model(checkpoint, compile=False)
    if tuple(model.input_shape[1:]) != tuple(meta["input_shape"]) or model.output_shape[-1] != 10:
        raise ValueError(f"{checkpoint}: input/output shape does not match its metadata")
    return model, meta


def predict(model, images, model_name, batch_size=DEFAULT_BATCH):
    """Softmax scores for raw images (N, 28, 28) in [0, 255], using the model's own preprocessing."""
    scores = []
    for start in range(0, len(images), batch_size):
        x = preprocess_images(images[start:start + batch_size], model_name)
        scores.append(model(x, training=False).numpy())
    scores = np.concatenate(scores)
    if scores.shape != (len(images), len(CLASS_NAMES)) or not np.isfinite(scores).all():
        raise ValueError("Unexpected or non-finite model output")
    return scores


# ----------------------------------------------------------------------------- metrics

def compute_metrics(labels, scores):
    predictions = scores.argmax(axis=1)
    classes = list(range(len(CLASS_NAMES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=classes, average=None, zero_division=0)
    return {
        "samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=classes, average="macro", zero_division=0)),
        "per_class": {name: {"precision": float(p), "recall": float(r), "f1": float(s), "support": int(n)}
                      for name, p, r, s, n in zip(CLASS_NAMES, precision, recall, f1, support)},
        "confusion_matrix": confusion_matrix(labels, predictions, labels=classes).tolist(),
        "zero_division": 0,
    }


def top_confusions(matrix, k=5):
    """Most frequent (true, predicted) off-diagonal pairs."""
    matrix = np.asarray(matrix)
    pairs = [(CLASS_NAMES[i], CLASS_NAMES[j], int(matrix[i, j]))
             for i in range(len(matrix)) for j in range(len(matrix)) if i != j and matrix[i, j]]
    return sorted(pairs, key=lambda p: -p[2])[:k]


# ----------------------------------------------------------------------------- figures

def plot_confusion(matrix, path, title, normalize=False):
    matrix = np.asarray(matrix, dtype=float)
    if normalize:
        matrix = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(matrix, annot=True, fmt=".2f" if normalize else ".0f", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar=False, ax=ax,
                annot_kws={"size": 7})
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(images, labels, scores, path, title, correct, count=16, seed=42):
    """Grid of correctly or wrongly classified images with true label, prediction and score."""
    predictions = scores.argmax(axis=1)
    pool = np.flatnonzero((predictions == labels) == correct)
    if not len(pool):
        return False
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(pool, size=min(count, len(pool)), replace=False))
    cols = 8
    rows = math.ceil(len(chosen) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 2.3), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, chosen):
        ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"T: {CLASS_NAMES[labels[i]]}\nP: {CLASS_NAMES[predictions[i]]} "
                     f"({scores[i, predictions[i]]:.2f})", fontsize=6.5,
                     color="black" if correct else "firebrick")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# ----------------------------------------------------------------------------- driver

def evaluate_registry(registry, output, split="validation", confirm_locked=False,
                      manifest=DEFAULT_MANIFEST, batch_size=DEFAULT_BATCH):
    if split == "test" and not confirm_locked:
        raise PermissionError("The official test split is evaluated only after model selection is "
                              "locked. Pass confirm_locked=True (--confirm-locked) to proceed.")
    output = Path(output) / split
    if output.exists():
        raise FileExistsError(f"Select a new evaluation output directory: {output}")
    entries = resolve_registry(registry)
    if not entries:
        raise ValueError("Registry has no entries")
    images, labels = load_split(split, manifest)
    output.mkdir(parents=True)
    rows, confusions = [], []
    for experiment, meta_path in entries.items():
        tf.keras.backend.clear_session()
        model, meta = load_checkpoint(meta_path)
        if meta["experiment_id"] != experiment:
            raise ValueError(f"Registry entry {experiment} points to {meta['experiment_id']}")
        scores = predict(model, images, meta["model"], batch_size)
        metrics = compute_metrics(labels, scores)
        folder = output / experiment
        folder.mkdir()
        write_json(folder / "metrics.json", {"experiment_id": experiment, "run_id": meta["run_id"],
                                             "model": meta["model"], "split": split, **metrics})
        (folder / "classification_report.txt").write_text(classification_report(
            labels, scores.argmax(axis=1), labels=list(range(10)), target_names=CLASS_NAMES,
            digits=4, zero_division=0), encoding="utf-8")
        np.savez_compressed(folder / "predictions.npz", scores=scores.astype(np.float32), labels=labels)
        name = f"{experiment} ({meta['model']}) - {split}"
        plot_confusion(metrics["confusion_matrix"], folder / "confusion_matrix.png", name)
        plot_confusion(metrics["confusion_matrix"], folder / "confusion_matrix_normalized.png",
                       name + ", row-normalized", normalize=True)
        plot_examples(images, labels, scores, folder / "errors.png", f"{name}: misclassified", False)
        plot_examples(images, labels, scores, folder / "correct.png", f"{name}: correct", True)
        rows.append({"experiment_id": experiment, "run_id": meta["run_id"], "model": meta["model"],
                     "split": split, "samples": metrics["samples"], "accuracy": metrics["accuracy"],
                     "macro_f1": metrics["macro_f1"],
                     **{f"f1_{c}": metrics["per_class"][c]["f1"] for c in CLASS_NAMES}})
        confusions += [{"experiment_id": experiment, "true": t, "predicted": p, "count": n}
                       for t, p, n in top_confusions(metrics["confusion_matrix"])]
        print(f"{experiment}: accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "results.csv", index=False)
    pd.DataFrame(confusions).to_csv(output / "top_confusions.csv", index=False)
    per_class = frame.set_index("experiment_id")[[f"f1_{c}" for c in CLASS_NAMES]]
    per_class.columns = CLASS_NAMES
    fig, ax = plt.subplots(figsize=(10, 0.6 * len(per_class) + 1.5))
    sns.heatmap(per_class, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1, ax=ax, cbar=False)
    ax.set(title=f"Per-class F1 ({split})", xlabel="", ylabel="")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output / "per_class_f1.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=frame, x="experiment_id", y="macro_f1", color="steelblue", ax=ax)
    ax.set(xlabel="Experiment", ylabel=f"Macro-F1 ({split})", ylim=(0, 1))
    for patch, value in zip(ax.patches, frame["macro_f1"]):
        ax.annotate(f"{value:.3f}", (patch.get_x() + patch.get_width() / 2, value),
                    ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "macro_f1_comparison.png", dpi=150)
    plt.close(fig)
    env = environment()
    env.pop("packages", None)
    write_json(output / "evaluation_metadata.json", {
        "split": split, "samples": int(len(labels)), "registry": str(Path(registry).resolve()),
        "entries": {k: str(v) for k, v in entries.items()}, "batch_size": batch_size,
        "preprocessing": "preprocess_images(raw, model_name), no augmentation, training=False",
        "zero_division": 0, "environment": env,
    })
    return frame
