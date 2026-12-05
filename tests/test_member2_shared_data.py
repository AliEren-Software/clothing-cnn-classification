"""Acceptance checks for the shared Fashion-MNIST publication (Keras download on first use)."""
import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src import data_loader, preprocessing
from src.efficientnet_b0 import build_efficientnet_b0
from src.member2_data import DEFAULT_MANIFEST, official_datasets, read_split, validate_distribution
from src.separable_cnn import build_separable_cnn
from src.utils import read_json


@pytest.fixture(scope="module")
def raw():
    return data_loader.load_fashion_mnist()


def test_shared_partitions(raw):
    (images, labels), (test_images, test_labels) = raw
    _, idx = read_split(DEFAULT_MANIFEST)
    validate_distribution(idx, labels, test_labels)
    expected = train_test_split(np.arange(len(labels)), test_size=10000, random_state=42,
                                stratify=labels)
    for key, values in zip(("train", "validation"), expected):
        np.testing.assert_array_equal(idx[key], values)
    actual = data_loader.check_duplicates_and_leakage(images, test_images, idx["train"], idx["validation"])
    assert actual == read_json(DEFAULT_MANIFEST.with_name("leakage_report.json"))["results"]
    assert all(count == 0 for count in actual.values())


@pytest.mark.parametrize("name", ["separable_cnn", "efficientnet_b0"])
def test_shared_input_and_forward(name, raw, monkeypatch):
    monkeypatch.setattr(data_loader, "load_fashion_mnist", lambda: raw)
    (train, val, test), _ = official_datasets(name, 8, 42, DEFAULT_MANIFEST)
    _, idx = read_split(DEFAULT_MANIFEST)
    (images, labels), (test_images, test_labels) = raw
    for ds, source, truth in ((val, images[idx["validation"][:8]], labels[idx["validation"][:8]]),
                              (test, test_images[:8], test_labels[:8])):
        x, y = next(iter(ds))
        np.testing.assert_array_equal(y, truth)
        np.testing.assert_array_equal(x, preprocessing.preprocess_images(source, name))
    x, _ = next(iter(train))
    model = build_separable_cnn() if name == "separable_cnn" else build_efficientnet_b0(weights=None)
    probabilities = model(x, training=False).numpy()
    assert probabilities.shape == (8, 10)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=1e-6)
