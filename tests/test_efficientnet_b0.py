import numpy as np
import tensorflow as tf

from src.efficientnet_b0 import BACKBONE, build_efficientnet_b0, configure_fine_tuning
from src.training import compile_model


def test_transfer_stages(tmp_path):
    tf.keras.utils.set_random_seed(42)
    model = build_efficientnet_b0(weights=None)
    base = model.get_layer(BACKBONE)
    assert model.input_shape == (None, 96, 96, 3)
    assert model.output_shape == (None, 10)
    assert not base.trainable_weights
    x = tf.random.uniform((2, 96, 96, 3), maxval=255)
    y = tf.constant([1, 2])
    compile_model(model, 0.001)
    frozen = base.get_weights()
    head = model.get_layer("classes").get_weights()
    model.train_on_batch(x, y)
    assert all(np.array_equal(a, b) for a, b in zip(frozen, base.get_weights()))
    assert any(not np.array_equal(a, b) for a, b in zip(head, model.get_layer("classes").get_weights()))
    e05 = tmp_path / "E05.keras"
    model.save(e05)
    original = e05.read_bytes()
    model = tf.keras.models.load_model(e05)
    old_optimizer = model.optimizer
    configure_fine_tuning(model)
    base = model.get_layer(BACKBONE)
    for layer in base.layers:
        expected = layer.name.startswith("block7a_") or layer.name == "top_conv"
        assert layer.trainable == (expected and not isinstance(layer, tf.keras.layers.BatchNormalization))
    bn = [v for l in base.layers if isinstance(l, tf.keras.layers.BatchNormalization)
          for v in (l.moving_mean, l.moving_variance)]
    before = [v.numpy() for v in bn]
    compile_model(model, 1e-5)
    assert model.optimizer is not old_optimizer
    model.train_on_batch(x, y)
    assert all(np.array_equal(a, b.numpy()) for a, b in zip(before, bn))
    model.save(tmp_path / "E06.keras")
    assert e05.read_bytes() == original
