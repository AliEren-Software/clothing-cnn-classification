import numpy as np
import tensorflow as tf

from src.preprocessing import preprocess_images
from src.resnet50 import BACKBONE, build_resnet50, configure_fine_tuning
from src.training import compile_model, load_config


def test_internal_preprocessing_matches_keras_caffe():
    raw = np.random.default_rng(42).integers(0, 256, (2, 28, 28), dtype=np.uint8)
    x = preprocess_images(raw, "resnet50")
    assert x.shape == (2, 96, 96, 3) and x.min() >= 0 and x.max() <= 255
    model = build_resnet50(weights=None)
    layer = model.get_layer("resnet50_caffe_preprocessing")
    expected = tf.keras.applications.resnet50.preprocess_input(x.copy())
    np.testing.assert_allclose(layer(x).numpy(), expected, atol=1e-4)


def test_transfer_stages(tmp_path):
    tf.keras.utils.set_random_seed(42)
    model = build_resnet50(weights=None)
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
    e07 = tmp_path / "E07.keras"
    model.save(e07)
    original = e07.read_bytes()
    model = tf.keras.models.load_model(e07)
    old_optimizer = model.optimizer
    configure_fine_tuning(model)
    base = model.get_layer(BACKBONE)
    for layer in base.layers:
        expected = layer.name.startswith("conv5_block3_")
        assert layer.trainable == (expected and not isinstance(layer, tf.keras.layers.BatchNormalization))
    bn = [v for l in base.layers if isinstance(l, tf.keras.layers.BatchNormalization)
          for v in (l.moving_mean, l.moving_variance)]
    before = [v.numpy() for v in bn]
    tuned = base.get_layer("conv5_block3_3_conv").get_weights()
    compile_model(model, 1e-5)
    assert model.optimizer is not old_optimizer
    model.train_on_batch(x, y)
    assert all(np.array_equal(a, b.numpy()) for a, b in zip(before, bn))
    assert any(not np.array_equal(a, b) for a, b in
               zip(tuned, base.get_layer("conv5_block3_3_conv").get_weights()))
    model.save(tmp_path / "E08.keras")
    assert e07.read_bytes() == original


def test_configs():
    e07, e08 = load_config("E07"), load_config("E08")
    assert e07["model"] == e08["model"] == "resnet50"
    assert (e07["learning_rate"], e07["batch_size"], e07["epochs"]) == (0.001, 64, 15)
    assert (e08["learning_rate"], e08["batch_size"], e08["epochs"]) == (0.00001, 32, 10)
    assert e08["freeze_batch_normalization"] is True
