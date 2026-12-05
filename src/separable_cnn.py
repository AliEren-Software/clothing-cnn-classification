"""Compact depthwise-separable Fashion-MNIST classifier."""
import tensorflow as tf


def build_separable_cnn(input_shape=(28, 28, 1), num_classes=10,
                        filters=(32, 64), dense_units=64, dropout=0.3):
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = inputs
    for index, width in enumerate(filters, start=1):
        x = layers.SeparableConv2D(
            width, 3, padding="same", activation="relu", depth_multiplier=1,
            use_bias=True, name=f"separable_{index}",
        )(x)
        x = layers.MaxPooling2D(2, strides=2, name=f"pool_{index}")(x)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(dense_units, activation="relu", name="features")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classes")(x)
    return tf.keras.Model(inputs, outputs, name="separable_cnn")
