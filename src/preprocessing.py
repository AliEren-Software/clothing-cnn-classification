
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as mobilenet_preprocess
)
from tensorflow.keras.applications.resnet50 import (
    preprocess_input as resnet_preprocess
)


def preprocess_images(images, model_name):
    """
    Convert raw Fashion-MNIST uint8 images into the
    correct input format for each CNN architecture.
    """

    images = np.asarray(images)

    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("Expected images with shape (N, 28, 28)")

    if model_name in ("standard_cnn", "separable_cnn"):
        return (images.astype(np.float32) / 255.0)[..., np.newaxis]

    if model_name in ("mobilenet_v2", "efficientnet_b0", "resnet50"):
        x = tf.convert_to_tensor(images[..., np.newaxis], dtype=tf.float32)
        x = tf.image.resize(x, (96, 96), method="bilinear")
        x = tf.image.grayscale_to_rgb(x)

        if model_name == "mobilenet_v2":
            x = mobilenet_preprocess(x)
        elif model_name == "resnet50":
            x = resnet_preprocess(x)
        # EfficientNetB0 expects raw [0,255] float32 input;
        # preprocessing is included inside the Keras model.

        return x.numpy()

    raise ValueError(f"Unknown model: {model_name}")


def build_training_augmentation():
    return tf.keras.Sequential([
        tf.keras.layers.RandomTranslation(
            height_factor=0.10,
            width_factor=0.10,
            fill_mode="constant",
            fill_value=0.0,
            interpolation="bilinear",
            seed=42
        )
    ], name="training_augmentation")

def visualize_augmentation(original, augmented):
    output_dir = Path("reports/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))

    for i in range(5):
        axes[0, i].imshow(original[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title("Original")
        axes[0, i].axis("off")

        axes[1, i].imshow(augmented[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title("Augmented")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "augmentation_samples.png", dpi=150)
    plt.close(fig)

    print("Augmentation images saved to reports/figures/")

if __name__ == "__main__":
    from tensorflow.keras.datasets import fashion_mnist

    (x_train, y_train), _ = fashion_mnist.load_data()

    sample = x_train[:8]

    for model_name in [
        "standard_cnn",
        "separable_cnn",
        "mobilenet_v2",
        "efficientnet_b0",
        "resnet50"
    ]:
        processed = preprocess_images(sample, model_name)

        print(
            model_name,
            "shape:", processed.shape,
            "dtype:", processed.dtype,
            "min:", float(processed.min()),
            "max:", float(processed.max())
        )

    augmentation = build_training_augmentation()

    original = preprocess_images(sample, "standard_cnn")

    augmented = augmentation(
        original,
        training=True
    ).numpy()

    assert augmented.shape == original.shape
    assert np.isfinite(augmented).all()
    assert augmented.min() >= 0.0
    assert augmented.max() <= 1.0

    print("\n===== AUGMENTATION TEST =====")
    print("Original shape:", original.shape)
    print("Augmented shape:", augmented.shape)
    print("Mean absolute difference:",
          float(np.mean(np.abs(original - augmented))))
    print("Augmentation test passed.")
    visualize_augmentation(original, augmented)    
