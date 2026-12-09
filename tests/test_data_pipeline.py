
import numpy as np

from src.data_loader import load_fashion_mnist
from src.preprocessing import preprocess_images


def test_data_pipeline():
    (x_train, y_train), (x_test, y_test) = load_fashion_mnist()

    # Dataset dimensions and labels
    assert x_train.shape == (60000, 28, 28)
    assert x_test.shape == (10000, 28, 28)

    assert np.issubdtype(y_train.dtype, np.integer)
    assert np.issubdtype(y_test.dtype, np.integer)

    assert np.all((y_train >= 0) & (y_train <= 9))
    assert np.all((y_test >= 0) & (y_test <= 9))

    # Test a small batch
    sample = x_train[:8]

    expected_shapes = {
        "standard_cnn": (8, 28, 28, 1),
        "separable_cnn": (8, 28, 28, 1),
        "mobilenet_v2": (8, 96, 96, 3),
        "efficientnet_b0": (8, 96, 96, 3),
        "resnet50": (8, 96, 96, 3)
    }

    for model_name, expected_shape in expected_shapes.items():
        processed = preprocess_images(sample, model_name)

        assert processed.shape == expected_shape
        assert processed.dtype == np.float32
        assert np.isfinite(processed).all()

        if model_name in ("standard_cnn", "separable_cnn"):
            assert processed.min() >= 0
            assert processed.max() <= 1

        elif model_name == "mobilenet_v2":
            assert processed.min() >= -1
            assert processed.max() <= 1

        elif model_name in ("efficientnet_b0", "resnet50"):
            assert processed.min() >= 0
            assert processed.max() <= 255

        print(f"PASS: {model_name}")

    print("\nALL DATA PIPELINE TESTS PASSED")


if __name__ == "__main__":
    test_data_pipeline()
