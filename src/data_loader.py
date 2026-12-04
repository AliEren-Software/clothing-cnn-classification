from tensorflow.keras.datasets import fashion_mnist
import numpy as np
from collections import Counter
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
import hashlib
import matplotlib.pyplot as plt

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def load_fashion_mnist():
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Test images:", x_test.shape)
    print("Test labels:", y_test.shape)
    print("Number of classes:", len(CLASS_NAMES))

    return (x_train, y_train), (x_test, y_test)


def analyze_dataset(x_train, y_train, x_test, y_test):
    print("\n===== DATASET ANALYSIS =====")

    print("Training dtype:", x_train.dtype)
    print("Test dtype:", x_test.dtype)
    print("Pixel range:", x_train.min(), "-", x_train.max())

    print("\nTraining class distribution:")
    train_counts = Counter(y_train)

    for label in range(len(CLASS_NAMES)):
        print(f"{CLASS_NAMES[label]}: {train_counts[label]}")

    print("\nTest class distribution:")
    test_counts = Counter(y_test)

    for label in range(len(CLASS_NAMES)):
        print(f"{CLASS_NAMES[label]}: {test_counts[label]}")

    print("\n===== QUALITY CHECKS =====")

    print("Missing/invalid training labels:",
          np.sum((y_train < 0) | (y_train >= 10)))

    print("Missing/invalid test labels:",
          np.sum((y_test < 0) | (y_test >= 10)))

    print("NaN values:", np.isnan(x_train).sum() + np.isnan(x_test).sum())
    print("Inf values:", np.isinf(x_train).sum() + np.isinf(x_test).sum())


def create_data_splits(y_train, output_dir="splits", seed=42):
    """
    Split the official 60,000 training samples into:
    - 50,000 training
    - 10,000 validation

    The official test set remains untouched.
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    indices = np.arange(len(y_train))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=10000,
        random_state=seed,
        stratify=y_train,
        shuffle=True
    )

    # Verify the partitions
    assert len(train_idx) == 50000
    assert len(val_idx) == 10000
    assert len(np.intersect1d(train_idx, val_idx)) == 0

    # Save indices for every team member
    np.save(output_path / "train_indices.npy", train_idx)
    np.save(output_path / "val_indices.npy", val_idx)

    manifest = {
        "dataset": "Fashion-MNIST",
        "seed": seed,
        "split_method": "stratified",
        "official_training_samples": len(y_train),
        "training_samples": len(train_idx),
        "validation_samples": len(val_idx),
        "official_test_samples": 10000,
        "train_indices_file": "train_indices.npy",
        "validation_indices_file": "val_indices.npy",
        "test_set": "official Fashion-MNIST test partition",
        "train_class_counts": np.bincount(
            y_train[train_idx], minlength=10
        ).tolist(),
        "validation_class_counts": np.bincount(
            y_train[val_idx], minlength=10
        ).tolist()
    }

    with open(output_path / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)

    print("\n===== STRATIFIED SPLIT =====")
    print("Training samples:", len(train_idx))
    print("Validation samples:", len(val_idx))
    print("Training class counts:", manifest["train_class_counts"])
    print("Validation class counts:", manifest["validation_class_counts"])
    print("Saved to:", output_path.resolve())

    return train_idx, val_idx

def check_duplicates_and_leakage(x_train, x_test, train_idx, val_idx):
    """
    Detect exact duplicate images and potential cross-split leakage.
    Uses SHA-256 hashes of image pixel data.
    """

    print("\n===== DUPLICATE & DATA LEAKAGE CHECKS =====")

    def get_hashes(images):
        return [
            hashlib.sha256(img.tobytes()).hexdigest()
            for img in images
        ]

    train_hashes = get_hashes(x_train[train_idx])
    val_hashes = get_hashes(x_train[val_idx])
    test_hashes = get_hashes(x_test)

    train_set = set(train_hashes)
    val_set = set(val_hashes)
    test_set = set(test_hashes)

    train_duplicates = len(train_hashes) - len(train_set)
    val_duplicates = len(val_hashes) - len(val_set)
    test_duplicates = len(test_hashes) - len(test_set)

    train_val_overlap = len(train_set & val_set)
    train_test_overlap = len(train_set & test_set)
    val_test_overlap = len(val_set & test_set)

    print("Train internal duplicates:", train_duplicates)
    print("Validation internal duplicates:", val_duplicates)
    print("Test internal duplicates:", test_duplicates)

    print("Train / Validation overlap:", train_val_overlap)
    print("Train / Test overlap:", train_test_overlap)
    print("Validation / Test overlap:", val_test_overlap)

    return {
        "train_duplicates": train_duplicates,
        "validation_duplicates": val_duplicates,
        "test_duplicates": test_duplicates,
        "train_validation_overlap": train_val_overlap,
        "train_test_overlap": train_test_overlap,
        "validation_test_overlap": val_test_overlap
    }

def visualize_dataset(x_train, y_train):
    """Save one sample image per Fashion-MNIST class."""

    output_dir = Path("reports/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))

    for label in range(10):
        sample_idx = np.where(y_train == label)[0][0]
        image = x_train[sample_idx]

        ax = axes.flat[label]
        ax.imshow(image, cmap="gray")
        ax.set_title(CLASS_NAMES[label])
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        output_dir / "fashion_mnist_samples.png",
        dpi=150
    )
    plt.close(fig)

    print("Sample images saved to reports/figures/")

if __name__ == "__main__":
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()

    analyze_dataset(x_train, y_train, x_test, y_test)

    train_idx, val_idx = create_data_splits(y_train)

    leakage_results = check_duplicates_and_leakage(
        x_train, x_test, train_idx, val_idx
    )

    leakage_report = {
        "method": "SHA-256 exact pixel comparison",
        "seed": 42,
        "results": leakage_results,
        "note": (
            "This check detects exact pixel duplicates only. "
            "Near-duplicate images are not covered."
        )
    }

    with open("splits/leakage_report.json", "w", encoding="utf-8") as f:
        json.dump(leakage_report, f, indent=4)

    print("\nLeakage report saved to splits/leakage_report.json")

    visualize_dataset(x_train, y_train)



    
