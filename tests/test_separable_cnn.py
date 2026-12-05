import numpy as np
import pytest
import tensorflow as tf

from src.separable_cnn import build_separable_cnn


@pytest.mark.parametrize("filters,dropout", [((32, 64), 0.3), ((32, 64, 128), 0.3), ((32, 64), 0.)])
def test_separable_model(filters, dropout, tmp_path):
    tf.keras.utils.set_random_seed(42)
    model = build_separable_cnn(filters=filters, dropout=dropout)
    assert model.input_shape == (None, 28, 28, 1)
    assert sum(isinstance(layer, tf.keras.layers.SeparableConv2D) for layer in model.layers) == len(filters)
    assert model.get_layer("dropout").rate == dropout
    if len(filters) == 2:
        assert model.count_params() == 7283
    images = tf.random.uniform((3, 28, 28, 1))
    output = model(images).numpy()
    assert output.shape == (3, 10)
    np.testing.assert_allclose(output.sum(axis=1), 1, atol=1e-6)
    before = model.get_layer("classes").kernel.numpy()
    model.compile("adam", loss="sparse_categorical_crossentropy")
    assert np.isfinite(model.train_on_batch(images, tf.constant([1, 2, 3])))
    assert not np.array_equal(before, model.get_layer("classes").kernel.numpy())
    path = tmp_path / "model.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path, compile=False)
    np.testing.assert_allclose(restored(images), model(images), atol=1e-6)


def test_matched_standard_reference_count():
    # Substitute only convolutions in a test fixture until Member 1 supplies E01.
    def substitute(layer):
        if isinstance(layer, tf.keras.layers.SeparableConv2D):
            return tf.keras.layers.Conv2D(layer.filters, 3, padding="same", activation="relu")
        return type(layer).from_config(layer.get_config())

    reference = tf.keras.models.clone_model(build_separable_cnn(), clone_function=substitute)
    assert reference.count_params() == 23626
